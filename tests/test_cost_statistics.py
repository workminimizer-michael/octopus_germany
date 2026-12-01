"""Tests for quarter-hour price capture and hourly cost statistics."""

# Mock fixtures intentionally mirror the production callback signatures.
# ruff: noqa: ANN001, ANN002, ANN003, ANN201, ARG002, D101, D102, D103, INP001
# ruff: noqa: PT009, PT027, SLF001

import asyncio
import tempfile
import types
import unittest
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import homeassistant  # noqa: F401
from homeassistant import loader
from homeassistant.config_entries import ConfigEntries
from homeassistant.core import HomeAssistant
from homeassistant.helpers import frame
from homeassistant.helpers.recorder import async_initialize_recorder
from homeassistant.setup import async_setup_component

from custom_components.octopus_germany import statistics as s
from custom_components.octopus_germany import statistics_reconciliation as r
from custom_components.octopus_germany.cost_statistics import (
    average_price,
    average_price_summaries,
    capture_quarter_prices,
    hourly_costs,
    last_month_summary,
    previous_month_bounds,
)
from custom_components.octopus_germany.sensor import (
    OctopusAverageElectricityPriceSensor,
    OctopusLastMonthElectricitySensor,
)

AT = datetime(2026, 10, 18, 0, tzinfo=UTC)  # 02:00 local, regular 24-hour day
NOW = datetime(2026, 10, 20, 12, tzinfo=UTC)
CONSUMPTION = (".1", ".2", ".3", ".4")
PRICES_CT = ("30", "20", "10", "-10")
# 36.5 EUR/month -> 36.5 * 12 / 365 = 1.2 EUR/day -> 0.05 EUR/hour.
STANDING_GROSS_EUR_PER_MONTH = "36.5"
# .1*.3 + .2*.2 + .3*.1 + .4*-.1 = .06 EUR energy + .05 standing share.
EXPECTED_HOUR_COST = Decimal("0.11")


def quarters(at=AT, values=CONSUMPTION):
    return [
        {
            "start_time": (at + i * r.QUARTER).isoformat(),
            "end_time": (at + (i + 1) * r.QUARTER).isoformat(),
            "value": value,
            "unit": "kwh",
        }
        for i, value in enumerate(values)
    ]


def forecast(at=AT, prices_ct=PRICES_CT):
    return [
        {
            "validFrom": (at + i * r.QUARTER).isoformat(),
            "validTo": (at + (i + 1) * r.QUARTER).isoformat(),
            "unitRateInformation": {
                "__typename": "SimpleProductUnitRateInformation",
                "latestGrossUnitRateCentsPerKwh": cents,
            },
        }
        for i, cents in enumerate(prices_ct)
    ]


def dynamic_product(**overrides):
    product = {
        "code": "DYNAMIC",
        "type": "TimeOfUse",
        "isTimeOfUse": True,
        "validFrom": "2026-01-01T00:00:00+01:00",
        "validTo": None,
        "standing_charge_gross_rates": [
            {
                "gross_eur_per_month": STANDING_GROSS_EUR_PER_MONTH,
                "valid_from": "2026-01-01T00:00:00+01:00",
                "valid_to": None,
            }
        ],
        "unitRateForecast": forecast(),
    }
    product.update(overrides)
    return product


def intervals(at=AT, values=CONSUMPTION):
    merged, _, conflicts = r.merge_measurements(
        {}, quarters(at, values), at, at + timedelta(days=1), at, NOW, "malo"
    )
    return merged, conflicts


class CapturePricesTests(unittest.TestCase):
    def test_captures_forecast_quarters_in_eur(self):
        prices, changed = capture_quarter_prices({}, [dynamic_product()], AT)
        self.assertEqual(changed, 4)
        self.assertEqual(prices[AT.isoformat()], "0.3")
        self.assertEqual(prices[(AT + 3 * r.QUARTER).isoformat()], "-0.1")

    def test_recapture_is_idempotent_and_updates_changed_prices(self):
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        same, changed = capture_quarter_prices(prices, [dynamic_product()], AT)
        self.assertEqual((same, changed), (prices, 0))
        updated = dynamic_product(
            unitRateForecast=forecast(prices_ct=("40", "20", "10", "-10"))
        )
        prices, changed = capture_quarter_prices(prices, [updated], AT)
        self.assertEqual(changed, 1)
        self.assertEqual(prices[AT.isoformat()], "0.4")

    def test_old_prices_are_dropped(self):
        old_key = (AT - timedelta(days=40)).isoformat()
        prices, _ = capture_quarter_prices({old_key: "0.3"}, [dynamic_product()], AT)
        self.assertNotIn(old_key, prices)

    def test_prices_outside_agreement_are_ignored(self):
        product = dynamic_product(validFrom=(AT + timedelta(hours=1)).isoformat())
        prices, changed = capture_quarter_prices({}, [product], AT)
        self.assertEqual((prices, changed), ({}, 0))


class HourlyCostsTests(unittest.TestCase):
    def test_quarter_price_times_consumption_plus_standing_share(self):
        cached, conflicts = intervals()
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        costs, counts = hourly_costs(
            cached, conflicts, prices, [dynamic_product()], "Europe/Berlin"
        )
        self.assertEqual(costs, {AT: EXPECTED_HOUR_COST})
        self.assertEqual(
            counts, {"missing_price_hours": 0, "missing_standing_charge_hours": 0}
        )

    def test_dynamic_hour_without_captured_price_is_skipped(self):
        cached, conflicts = intervals()
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        prices.pop((AT + r.QUARTER).isoformat())
        costs, counts = hourly_costs(
            cached, conflicts, prices, [dynamic_product()], "Europe/Berlin"
        )
        self.assertEqual(costs, {})
        self.assertEqual(counts["missing_price_hours"], 1)

    def test_fixed_price_tariff_needs_no_capture(self):
        cached, conflicts = intervals()
        product = dynamic_product(
            isTimeOfUse=False, type="Simple", grossRate="30", unitRateForecast=[]
        )
        costs, _ = hourly_costs(cached, conflicts, {}, [product], "Europe/Berlin")
        # 1.0 kWh * 0.30 EUR + 0.05 EUR standing share.
        self.assertEqual(costs, {AT: Decimal("0.35")})

    def test_dst_day_spreads_standing_charge_over_25_hours(self):
        at = datetime(2026, 10, 25, 0, tzinfo=UTC)
        cached, conflicts = intervals(at)
        product = dynamic_product(unitRateForecast=forecast(at))
        prices, _ = capture_quarter_prices({}, [product], at)
        costs, _ = hourly_costs(cached, conflicts, prices, [product], "Europe/Berlin")
        self.assertEqual(costs[at], Decimal("0.06") + Decimal("1.2") / 25)

    def test_missing_standing_charge_is_counted(self):
        cached, conflicts = intervals()
        product = dynamic_product(standing_charge_gross_rates=[])
        prices, _ = capture_quarter_prices({}, [product], AT)
        costs, counts = hourly_costs(
            cached, conflicts, prices, [product], "Europe/Berlin"
        )
        self.assertEqual(costs, {AT: Decimal("0.06")})
        self.assertEqual(counts["missing_standing_charge_hours"], 1)


class RebuildCostTests(unittest.TestCase):
    def test_negative_amounts_are_accepted_by_cost_parser(self):
        changes, _ = r.rebuild_statistics(
            [],
            {AT: Decimal("-0.02"), AT + timedelta(hours=1): Decimal("0.05")},
            AT,
            NOW,
            value_parser=r.decimal_amount,
        )
        self.assertEqual([row["sum"] for row in changes], [-0.02, 0.03])
        # Existing negative cost rows are read back with the cost parser,
        # while the energy default still rejects them.
        existing = [{"start": AT, "state": -0.02, "sum": -0.02}]
        later = {AT + timedelta(hours=1): Decimal("0.05")}
        changes, _ = r.rebuild_statistics(
            existing, later, AT, NOW, value_parser=r.decimal_amount
        )
        self.assertEqual(changes[-1]["sum"], 0.03)
        with self.assertRaises(ValueError):
            r.rebuild_statistics(existing, later, AT, NOW)


class CostImporterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.persisted = None
        self.rows: dict[str, list[dict]] = {}
        self.metadata: dict[str, dict] = {}
        self.api = types.SimpleNamespace(
            fetch_electricity_measurements_range=AsyncMock(return_value=quarters())
        )
        self.coordinator = types.SimpleNamespace(
            data={
                "A-TEST": {
                    "property_ids": ["p"],
                    "malo_number": "malo",
                    "meter": {"number": "test"},
                    "products": [dynamic_product()],
                }
            },
            async_add_listener=MagicMock(return_value=MagicMock()),
        )
        self.hass = types.SimpleNamespace(
            config=types.SimpleNamespace(time_zone="Europe/Berlin"),
            loop=asyncio.get_running_loop(),
        )
        self.store = types.SimpleNamespace(
            async_load=AsyncMock(return_value=None),
            async_save=AsyncMock(side_effect=self.save),
        )
        self.recorder = types.SimpleNamespace(
            async_add_executor_job=AsyncMock(side_effect=self.read),
            queue_task=MagicMock(side_effect=lambda task: task.future.set_result(None)),
        )
        self.patches = [
            patch.object(s, "Store", return_value=self.store),
            patch.object(s, "get_instance", return_value=self.recorder),
            patch.object(s, "async_add_external_statistics", side_effect=self.write),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])
        self.importer = s.StatisticsReconciler(
            self.hass, self.api, self.coordinator, ["A-TEST"], "entry"
        )

    async def save(self, data):
        self.persisted = deepcopy(data)

    async def read(self, fn, hass, start, end, ids, *args):
        statistic_id = next(iter(ids))
        return {
            statistic_id: [
                deepcopy(x)
                for x in self.rows.get(statistic_id, [])
                if x["start"] >= start
            ]
        }

    def write(self, hass, metadata, changes):
        statistic_id = metadata["statistic_id"]
        self.metadata[statistic_id] = metadata
        rows = {x["start"]: x for x in self.rows.get(statistic_id, [])}
        rows.update({x["start"]: deepcopy(x) for x in changes})
        self.rows[statistic_id] = list(rows.values())

    async def test_cost_statistic_written_in_eur_next_to_consumption(self):
        await self.importer.async_run(NOW)
        cost_id = "octopus_germany:electricity_a_test_cost"
        consumption_id = "octopus_germany:electricity_a_test_consumption"
        self.assertEqual(self.rows[consumption_id][0]["state"], 1.0)
        self.assertEqual(len(self.rows[cost_id]), 1)
        self.assertAlmostEqual(self.rows[cost_id][0]["state"], 0.11)
        self.assertAlmostEqual(self.rows[cost_id][0]["sum"], 0.11)
        self.assertEqual(self.metadata[cost_id]["unit_of_measurement"], "EUR")
        self.assertIsNone(self.metadata[cost_id]["unit_class"])
        self.assertEqual(self.metadata[consumption_id]["unit_of_measurement"], "kWh")
        self.assertEqual(
            len(self.persisted["accounts"]["A-TEST"]["prices"]), len(PRICES_CT)
        )

    async def test_average_price_summaries_are_published(self):
        listener = MagicMock()
        self.importer.async_add_summary_listener(listener)
        await self.importer.async_run(NOW)
        listener.assert_called_once()
        summaries = self.importer.price_summaries["A-TEST"]
        self.assertEqual(set(summaries), {"yesterday", "last_30_days", "last_month"})
        self.assertAlmostEqual(
            summaries["last_30_days"]["average_price_eur_per_kwh"], 0.06
        )

    async def test_prices_survive_when_forecast_is_gone(self):
        await self.importer.async_run(NOW)
        self.coordinator.data["A-TEST"]["products"] = [
            dynamic_product(unitRateForecast=[])
        ]
        self.importer.next_scheduled_run = None
        await self.importer.async_run(NOW)
        cost_id = "octopus_germany:electricity_a_test_cost"
        self.assertAlmostEqual(self.rows[cost_id][0]["sum"], 0.11)
        self.assertEqual(
            len(self.importer.data["accounts"]["A-TEST"]["prices"]), len(PRICES_CT)
        )

    async def test_prices_are_captured_even_when_fetch_is_empty(self):
        self.api.fetch_electricity_measurements_range.return_value = []
        await self.importer.async_run(NOW)
        self.assertEqual(
            len(self.persisted["accounts"]["A-TEST"]["prices"]), len(PRICES_CT)
        )

    async def test_cost_failure_does_not_block_consumption_checkpoint(self):
        with (
            patch.object(s, "hourly_costs", side_effect=RuntimeError("boom")),
            self.assertLogs(s._LOGGER, level="ERROR"),
        ):
            await self.importer.async_run(NOW)
        self.assertEqual(self.importer.status["phase"], "complete")
        self.assertIn("intervals", self.persisted["accounts"]["A-TEST"])


class AveragePriceTests(unittest.TestCase):
    def test_consumption_weighted_average_and_effective_price(self):
        cached, conflicts = intervals()
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        day = AT.astimezone(ZoneInfo("Europe/Berlin")).date()
        result = average_price(
            cached, conflicts, prices, [dynamic_product()], "Europe/Berlin", day, day
        )
        # 0.06 EUR for 1.0 kWh; plus 1.2 EUR standing charge for that day.
        self.assertAlmostEqual(result["average_price_eur_per_kwh"], 0.06)
        self.assertAlmostEqual(result["effective_price_eur_per_kwh"], 1.26)
        self.assertAlmostEqual(result["consumption_kwh"], 1.0)
        self.assertAlmostEqual(result["total_cost_eur"], 1.26)
        self.assertEqual(result["priced_quarters"], 4)
        self.assertEqual(result["expected_quarters"], 96)
        self.assertFalse(result["complete"])
        self.assertEqual(result["priced_days"], 1)

    def test_unpriced_quarters_are_excluded_from_weighting(self):
        cached, conflicts = intervals()
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        prices.pop((AT + 3 * r.QUARTER).isoformat())  # drop the 0.4 kWh quarter
        day = AT.astimezone(ZoneInfo("Europe/Berlin")).date()
        result = average_price(
            cached, conflicts, prices, [dynamic_product()], "Europe/Berlin", day, day
        )
        # (.1*.3 + .2*.2 + .3*.1) / .6 kWh = 0.1666...
        self.assertAlmostEqual(result["average_price_eur_per_kwh"], 0.166667)
        self.assertEqual(result["priced_quarters"], 3)

    def test_no_data_returns_none(self):
        day = AT.date()
        result = average_price({}, set(), {}, [], "Europe/Berlin", day, day)
        self.assertIsNone(result["average_price_eur_per_kwh"])
        self.assertEqual(result["coverage_percent"], 0)

    def test_summaries_cover_yesterday_and_last_30_days(self):
        cached, conflicts = intervals()
        prices, _ = capture_quarter_prices({}, [dynamic_product()], AT)
        now = AT + timedelta(days=1)
        summaries = average_price_summaries(
            cached, conflicts, prices, [dynamic_product()], "Europe/Berlin", now
        )
        self.assertEqual(summaries["yesterday"]["first_day"], "2026-10-18")
        self.assertEqual(summaries["last_30_days"]["first_day"], "2026-09-19")
        self.assertEqual(summaries["last_30_days"]["last_day"], "2026-10-18")
        self.assertAlmostEqual(
            summaries["last_30_days"]["average_price_eur_per_kwh"], 0.06
        )


class AveragePriceSensorTests(unittest.TestCase):
    def test_sensor_reads_summary_and_updates_on_notification(self):
        reconciler = types.SimpleNamespace(
            price_summaries={},
            async_add_summary_listener=MagicMock(return_value=MagicMock()),
        )
        sensor = OctopusAverageElectricityPriceSensor("A-TEST", reconciler, "yesterday")
        self.assertIsNone(sensor.native_value)
        self.assertEqual(
            sensor.unique_id, "octopus_A-TEST_average_electricity_price_yesterday"
        )
        reconciler.price_summaries["A-TEST"] = {
            "yesterday": {
                "average_price_eur_per_kwh": 0.2512,
                "effective_price_eur_per_kwh": 0.3,
                "complete": True,
            }
        }
        self.assertEqual(sensor.native_value, 0.2512)
        self.assertEqual(
            sensor.extra_state_attributes,
            {"effective_price_eur_per_kwh": 0.3, "complete": True},
        )
        sensor.async_on_remove = MagicMock()
        asyncio.run(sensor.async_added_to_hass())
        reconciler.async_add_summary_listener.assert_called_once()


class LastMonthSummaryTests(unittest.TestCase):
    def test_previous_month_bounds_use_local_calendar_month(self):
        # 00:30 local on 1 December is still November in UTC.
        now = datetime(2026, 11, 30, 23, 30, tzinfo=UTC)
        start, end, first, last = previous_month_bounds(now, "Europe/Berlin")
        self.assertEqual(
            (first.isoformat(), last.isoformat()), ("2026-11-01", "2026-11-30")
        )
        self.assertEqual(start, datetime(2026, 10, 31, 23, tzinfo=UTC))
        self.assertEqual(end, datetime(2026, 11, 30, 23, tzinfo=UTC))

    def test_expected_hours_follow_dst(self):
        rows = []
        march = last_month_summary(
            rows, rows, datetime(2026, 4, 10, tzinfo=UTC), "Europe/Berlin"
        )
        october = last_month_summary(
            rows, rows, datetime(2026, 11, 10, tzinfo=UTC), "Europe/Berlin"
        )
        self.assertEqual(march["expected_hours"], 743)
        self.assertEqual(october["expected_hours"], 745)
        self.assertIsNone(march["consumption_kwh"])
        self.assertIsNone(march["cost_eur"])

    def test_totals_coverage_and_effective_price(self):
        hour = datetime(2026, 11, 2, 10, tzinfo=UTC)
        consumption = [
            {"start": hour.timestamp(), "change": 1.5},
            {"start": (hour + timedelta(hours=1)).timestamp(), "change": 0.5},
            {"start": (hour + timedelta(hours=2)).timestamp(), "change": None},
        ]
        cost = [{"start": hour.timestamp(), "change": 0.45}]
        result = last_month_summary(
            consumption, cost, datetime(2026, 12, 1, 8, tzinfo=UTC), "Europe/Berlin"
        )
        self.assertEqual(result["month"], "2026-11")
        self.assertAlmostEqual(result["consumption_kwh"], 2.0)
        self.assertAlmostEqual(result["cost_eur"], 0.45)
        self.assertAlmostEqual(result["priced_consumption_kwh"], 1.5)
        self.assertAlmostEqual(result["effective_price_eur_per_kwh"], 0.3)
        self.assertEqual(result["consumption_hours"], 2)
        self.assertEqual(result["cost_hours"], 1)
        self.assertEqual(result["expected_hours"], 720)
        self.assertFalse(result["cost_complete"])


class LastMonthSensorTests(unittest.TestCase):
    def test_sensors_read_last_month_summary(self):
        reconciler = types.SimpleNamespace(
            price_summaries={},
            async_add_summary_listener=MagicMock(return_value=MagicMock()),
        )
        consumption = OctopusLastMonthElectricitySensor(
            "A-TEST", reconciler, "consumption"
        )
        cost = OctopusLastMonthElectricitySensor("A-TEST", reconciler, "cost")
        self.assertIsNone(consumption.native_value)
        self.assertEqual(cost.unique_id, "octopus_A-TEST_electricity_cost_last_month")
        reconciler.price_summaries["A-TEST"] = {
            "last_month": {
                "month": "2026-11",
                "consumption_kwh": 250.5,
                "cost_eur": 80.12,
                "effective_price_eur_per_kwh": 0.32,
                "consumption_complete": True,
                "cost_complete": False,
            }
        }
        self.assertEqual(consumption.native_value, 250.5)
        self.assertEqual(cost.native_value, 80.12)
        self.assertEqual(
            consumption.extra_state_attributes,
            {"month": "2026-11", "consumption_complete": True},
        )
        self.assertEqual(
            cost.extra_state_attributes,
            {
                "month": "2026-11",
                "effective_price_eur_per_kwh": 0.32,
                "cost_complete": False,
            },
        )


class RealRecorderCostTests(unittest.IsolatedAsyncioTestCase):
    async def test_cost_statistic_round_trips_through_real_recorder(self):
        with tempfile.TemporaryDirectory(prefix="octopus-cost-test-") as directory:
            hass = HomeAssistant(directory)
            hass.config.time_zone = "Europe/Berlin"
            loader.async_setup(hass)
            frame.async_setup(hass)
            async_initialize_recorder(hass)
            hass.config_entries = ConfigEntries(hass, {})
            await hass.config_entries.async_initialize()
            try:
                self.assertTrue(
                    await async_setup_component(
                        hass,
                        "recorder",
                        {
                            "recorder": {
                                "db_url": f"sqlite:///{directory}/recorder.db",
                                "auto_purge": False,
                                "auto_repack": False,
                            }
                        },
                    )
                )
                await hass.async_start()
                api = types.SimpleNamespace(
                    fetch_electricity_measurements_range=AsyncMock(
                        return_value=quarters()
                    )
                )
                coordinator = types.SimpleNamespace(
                    data={
                        "A-TEST": {
                            "property_ids": ["p"],
                            "malo_number": "malo",
                            "products": [dynamic_product()],
                        }
                    }
                )
                importer = s.StatisticsReconciler(
                    hass, api, coordinator, ["A-TEST"], "cost-entry"
                )
                await importer.async_run(NOW)
                await importer.async_run(NOW)
                recorder = s.get_instance(hass)
                statistic_id = "octopus_germany:electricity_a_test_cost"
                result = await recorder.async_add_executor_job(
                    s.statistics_during_period,
                    hass,
                    AT,
                    None,
                    {statistic_id},
                    "hour",
                    None,
                    {"state", "sum"},
                )
                rows = result[statistic_id]
                self.assertEqual(len(rows), 1)
                self.assertAlmostEqual(rows[0]["state"], 0.11)
                self.assertAlmostEqual(rows[0]["sum"], 0.11)
                # One month later, October is "last month" and read back from
                # the recorder's long-term statistics.
                await importer.async_run(datetime(2026, 11, 5, 12, tzinfo=UTC))
                summary = importer.price_summaries["A-TEST"]["last_month"]
                self.assertEqual(summary["month"], "2026-10")
                self.assertAlmostEqual(summary["consumption_kwh"], 1.0)
                self.assertAlmostEqual(summary["cost_eur"], 0.11)
                self.assertEqual(summary["cost_hours"], 1)
                self.assertEqual(summary["expected_hours"], 745)
            finally:
                await hass.async_stop()


if __name__ == "__main__":
    unittest.main()
