"""Restart-safe, correction-aware Octopus external statistics reconciliation."""

from __future__ import annotations

import asyncio
import logging
import math
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from homeassistant.components.recorder.models import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
)
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    statistics_during_period,
)
from homeassistant.components.recorder.tasks import SynchronizeTask
from homeassistant.helpers.recorder import get_instance
from homeassistant.helpers.storage import Store

from .api.smart_meter import SmartMeterFetchError
from .const import DOMAIN
from .cost_statistics import (
    average_price_summaries,
    capture_quarter_prices,
    hourly_costs,
    last_month_summary,
    previous_month_bounds,
)
from .statistics_reconciliation import (
    complete_hours,
    decimal_amount,
    merge_measurements,
    rebuild_statistics,
    utc_datetime,
    window_bounds,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .coordinator import OctopusDataCoordinator

_LOGGER = logging.getLogger(__name__)
RECONCILIATION_VERSION = 1
LOOKBACK_DAYS = 30
RECENT_DAYS = 7
# Prices are kept slightly longer than the consumption window they price.
PRICE_RETENTION_DAYS = LOOKBACK_DAYS + 2
FULL_SCAN_HOUR = 6
STATISTICS_TOLERANCE = 0.0000005
SCAN_INTERVAL = timedelta(minutes=30)


class StatisticsReconciler:
    """One serialized importer and managed interval cache per config entry."""

    def __init__(
        self,
        hass: HomeAssistant,
        api: Any,
        coordinator: OctopusDataCoordinator,
        account_numbers: list[str],
        entry_id: str,
    ) -> None:
        """Initialize the importer for one config entry."""
        self.hass = hass
        self.api = api
        self.coordinator = coordinator
        self.account_numbers = account_numbers
        self.store = Store(hass, 1, f"{DOMAIN}.statistics_reconciliation.{entry_id}")
        self.data: dict[str, Any] = {"accounts": {}}
        self.lock = asyncio.Lock()
        self.task: asyncio.Task | None = None
        self.stopped = False
        self.status: dict[str, Any] = {"phase": "idle"}
        self.next_scheduled_run: datetime | None = None
        self.price_summaries: dict[str, dict[str, dict[str, Any]]] = {}
        self._summary_listeners: list[Callable[[], None]] = []

    def async_add_summary_listener(
        self, listener: Callable[[], None]
    ) -> Callable[[], None]:
        """Register a callback for updated average-price summaries."""
        self._summary_listeners.append(listener)

        def remove() -> None:
            if listener in self._summary_listeners:
                self._summary_listeners.remove(listener)

        return remove

    async def async_load(self) -> None:
        """Restore intervals and successful full-scan date across restarts."""
        self.data = await self.store.async_load() or {"accounts": {}}

    def schedule(self) -> None:
        """Coalesce notifications and limit scans independently of SmartFlex polling."""
        now = datetime.now(UTC)
        if (
            self.stopped
            or (self.task is not None and not self.task.done())
            or (self.next_scheduled_run is not None and now < self.next_scheduled_run)
        ):
            return
        self.next_scheduled_run = now + SCAN_INTERVAL
        self.task = self.hass.async_create_background_task(
            self.async_run(), f"{DOMAIN} statistics reconciliation"
        )

    def stop(self) -> None:
        """Cancel the task when unloading; an interrupted run is never checkpointed."""
        self.stopped = True
        if self.task is not None:
            self.task.cancel()

    async def async_run(self, now: datetime | None = None) -> None:
        """Fetch -> validate -> recorder upsert -> read back -> checkpoint."""
        if self.stopped or self.lock.locked():
            return
        async with self.lock:
            for account_num in self.account_numbers:
                if self.stopped:
                    return
                try:
                    await self._async_reconcile(account_num, now or datetime.now(UTC))
                except asyncio.CancelledError:
                    raise
                except (SmartMeterFetchError, TimeoutError) as err:
                    self.status["phase"] = "fetch_failed"
                    _LOGGER.warning(
                        "Octopus statistics fetch failed for %s; retained data, "
                        "retry on a later scan: %s",
                        account_num,
                        err,
                    )
                except Exception:
                    self.status["phase"] = "failed"
                    # API, validation, storage and recorder failures never mark a
                    # scan successful; the next coordinator update retries.
                    _LOGGER.exception(
                        "Octopus statistics reconciliation failed for %s", account_num
                    )

    async def _async_reconcile(  # noqa: PLR0915
        self, account_num: str, now: datetime
    ) -> None:
        account = (self.coordinator.data or {}).get(account_num, {})
        safe_account = account_num.replace("-", "_").lower()
        statistic_id = f"{DOMAIN}:electricity_{safe_account}_consumption"
        await self._async_replay_pending_statistics(account_num, statistic_id, account)
        old = self.data["accounts"].get(account_num, {})
        properties = account.get("property_ids", [])
        malo = account.get("malo_number")
        if not properties or not malo:
            return
        old = await self._async_capture_prices(account_num, account, old, now)
        self.status = {"phase": "fetching", "started_at": now.isoformat()}
        zone = self.hass.config.time_zone
        local_now = now.astimezone(ZoneInfo(zone))
        full = not old.get("last_full_scan") or (
            local_now.hour >= FULL_SCAN_HOUR
            and old["last_full_scan"] != local_now.date().isoformat()
        )
        cutoff, end = window_bounds(now, zone, LOOKBACK_DAYS)
        start, _ = window_bounds(now, zone, LOOKBACK_DAYS if full else RECENT_DAYS)
        self.status.update(start=start.isoformat(), end=end.isoformat())
        async with asyncio.timeout(600):
            readings = await self.api.fetch_electricity_measurements_range(
                properties[0], malo, start.isoformat(), end.isoformat(), zone, "15min"
            )
        if not readings:
            self.status["phase"] = "empty_response"
            _LOGGER.warning(
                "Octopus %s: no intervals returned; statistics retained", account_num
            )
            return
        intervals, counts, conflicts = merge_measurements(
            old.get("intervals", {}), readings, start, end, cutoff, now, str(malo)
        )
        if not (
            counts["added"]
            + counts["corrected"]
            + counts["metadata_changed"]
            + counts["identical"]
        ):
            self.status["phase"] = "invalid_response"
            _LOGGER.warning(
                "Octopus %s: no valid unambiguous intervals; retry required (%s)",
                account_num,
                counts,
            )
            return
        hours = complete_hours(intervals, conflicts)
        incomplete = len(
            {utc_datetime(key).replace(minute=0) for key in intervals}
        ) - len(hours)
        if conflicts:
            _LOGGER.warning(
                "Octopus %s: conflicting intervals retained, not adopted: %s",
                account_num,
                sorted(conflicts)[:12],
            )
        recorder = get_instance(self.hass)
        self.status.update(phase="reading_statistics", received_intervals=len(readings))
        # Read the true preceding sum, never assume a seven-day baseline.
        history = await recorder.async_add_executor_job(
            statistics_during_period,
            self.hass,
            datetime(1970, 1, 1, tzinfo=UTC),
            None,
            {statistic_id},
            "hour",
            {"energy": "kWh"},
            {"state", "sum"},
        )
        changes, unverified = rebuild_statistics(
            history.get(statistic_id, []), hours, cutoff, now
        )
        if changes:
            # Persist the original sums before writing, so retries/restarts never
            # derive a new baseline from a partial or unverified recorder write.
            journal = deepcopy(self.data)
            journal["accounts"].setdefault(account_num, {})["pending_statistics"] = [
                {**row, "start": row["start"].isoformat()} for row in changes
            ]
            await self.store.async_save(journal)
            self.data = journal
            await self._async_write_statistics(
                account_num, statistic_id, account, changes
            )
        candidate = deepcopy(self.data)
        candidate["accounts"][account_num] = {
            "intervals": intervals,
            "prices": old.get("prices", {}),
            "last_success": now.isoformat(),
            "last_full_scan": (
                local_now.date() - timedelta(days=local_now.hour < FULL_SCAN_HOUR)
            ).isoformat()
            if full
            else old.get("last_full_scan"),
            "diagnostics": {
                **counts,
                "written_hours": len(changes),
                "complete_hours": len(hours),
                "incomplete_hours": incomplete,
                "unverified_hours": unverified,
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
        }
        self.status["phase"] = "saving_checkpoint"
        await self.store.async_save(candidate)
        self.data = candidate
        self.status["phase"] = "complete"
        log = (
            _LOGGER.warning
            if (counts["invalid"] or counts["conflicts"] or unverified)
            else _LOGGER.info
        )
        log(
            "Octopus %s %s-day reconciliation: %s; complete_hours=%s, "
            "unverified_legacy_hours=%s, written_hours=%s",
            account_num,
            LOOKBACK_DAYS if full else RECENT_DAYS,
            counts,
            len(hours),
            unverified,
            len(changes),
        )
        try:
            await self._async_reconcile_costs(
                account_num, account, intervals, conflicts, cutoff, now
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            # Cost statistics never block the consumption checkpoint.
            _LOGGER.exception("Octopus %s cost statistics failed", account_num)

    async def _async_capture_prices(
        self,
        account_num: str,
        account: Mapping[str, Any],
        old: dict[str, Any],
        now: datetime,
    ) -> dict[str, Any]:
        """Persist today's/tomorrow's quarter prices before they disappear."""
        retained_start, _ = window_bounds(
            now, self.hass.config.time_zone, PRICE_RETENTION_DAYS
        )
        cached = old.get("prices", {})
        prices, changed = capture_quarter_prices(
            cached, account.get("products") or [], retained_start
        )
        if not changed and len(prices) == len(cached):
            return old
        updated = deepcopy(self.data)
        account_store = updated["accounts"].setdefault(account_num, {})
        account_store["prices"] = prices
        await self.store.async_save(updated)
        self.data = updated
        _LOGGER.debug(
            "Octopus %s: captured %d changed quarter prices (%d cached)",
            account_num,
            changed,
            len(prices),
        )
        return account_store

    async def _async_reconcile_costs(  # noqa: PLR0913
        self,
        account_num: str,
        account: Mapping[str, Any],
        intervals: dict[str, Any],
        conflicts: set[str],
        cutoff: datetime,
        now: datetime,
    ) -> None:
        """Write hourly gross cost (quarter price x quarter consumption + standing)."""
        safe_account = account_num.replace("-", "_").lower()
        statistic_id = f"{DOMAIN}:electricity_{safe_account}_cost"
        prices = self.data["accounts"].get(account_num, {}).get("prices", {})
        costs, counts = hourly_costs(
            intervals,
            conflicts,
            prices,
            account.get("products") or [],
            self.hass.config.time_zone,
        )
        changes: list[StatisticData] = []
        if costs:
            recorder = get_instance(self.hass)
            history = await recorder.async_add_executor_job(
                statistics_during_period,
                self.hass,
                datetime(1970, 1, 1, tzinfo=UTC),
                None,
                {statistic_id},
                "hour",
                None,
                {"state", "sum"},
            )
            changes, _ = rebuild_statistics(
                history.get(statistic_id, []),
                costs,
                cutoff,
                now,
                value_parser=decimal_amount,
            )
            if changes:
                meter = (account.get("meter") or {}).get("number", account_num)
                await self._async_write_statistics(
                    account_num,
                    statistic_id,
                    account,
                    changes,
                    name=f"Electricity Cost ({meter}/{account_num})",
                    unit="EUR",
                    unit_class=None,
                    units=None,
                )
        summaries = average_price_summaries(
            intervals,
            conflicts,
            prices,
            account.get("products") or [],
            self.hass.config.time_zone,
            now,
        )
        try:
            summaries["last_month"] = await self._async_last_month_summary(
                safe_account, now
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            # Keep the average prices current even if the recorder read fails.
            _LOGGER.exception("Octopus %s last-month summary failed", account_num)
        self.price_summaries[account_num] = summaries
        for listener in list(self._summary_listeners):
            listener()
        _LOGGER.info(
            "Octopus %s cost statistics: priced_hours=%d, written_hours=%d, "
            "missing_price_hours=%d, missing_standing_charge_hours=%d, "
            "cached_prices=%d",
            account_num,
            len(costs),
            len(changes),
            counts["missing_price_hours"],
            counts["missing_standing_charge_hours"],
            len(prices),
        )

    async def _async_last_month_summary(
        self, safe_account: str, now: datetime
    ) -> dict[str, Any]:
        """Read last month's hourly consumption and cost from the recorder."""
        zone = self.hass.config.time_zone
        start, end, _, _ = previous_month_bounds(now, zone)
        consumption_id = f"{DOMAIN}:electricity_{safe_account}_consumption"
        cost_id = f"{DOMAIN}:electricity_{safe_account}_cost"
        history = await get_instance(self.hass).async_add_executor_job(
            statistics_during_period,
            self.hass,
            start,
            end,
            {consumption_id, cost_id},
            "hour",
            {"energy": "kWh"},
            {"change"},
        )
        return last_month_summary(
            history.get(consumption_id, []), history.get(cost_id, []), now, zone
        )

    async def _async_replay_pending_statistics(
        self, account_num: str, statistic_id: str, account: Mapping[str, Any]
    ) -> None:
        """Recover the original batch before reading a potentially changed baseline."""
        if not (
            pending := self.data["accounts"]
            .get(account_num, {})
            .get("pending_statistics")
        ):
            return
        changes = [
            StatisticData(
                start=utc_datetime(row["start"]), state=row["state"], sum=row["sum"]
            )
            for row in pending
        ]
        await self._async_write_statistics(account_num, statistic_id, account, changes)
        recovered = deepcopy(self.data)
        recovered["accounts"][account_num].pop("pending_statistics")
        await self.store.async_save(recovered)
        self.data = recovered

    async def _async_write_statistics(  # noqa: PLR0913
        self,
        account_num: str,
        statistic_id: str,
        account: Mapping[str, Any],
        changes: list[StatisticData],
        *,
        name: str | None = None,
        unit: str = "kWh",
        unit_class: str | None = "energy",
        units: dict[str, str] | None = None,
    ) -> None:
        """Replay a durable batch and verify it before advancing the checkpoint."""
        self.status.update(phase="writing_statistics", changed_hours=len(changes))
        meter = (account.get("meter") or {}).get("number", account_num)
        if units is None and unit_class == "energy":
            units = {"energy": unit}
        async_add_external_statistics(
            self.hass,
            StatisticMetaData(
                has_mean=False,
                mean_type=StatisticMeanType.NONE,
                has_sum=True,
                name=name or f"Electricity Consumption ({meter}/{account_num})",
                source=DOMAIN,
                statistic_id=statistic_id,
                unit_of_measurement=unit,
                unit_class=unit_class,
            ),
            changes,
        )
        recorder = get_instance(self.hass)
        # async_block_till_done can miss an import already dequeued by the thread.
        # Always enqueue a commit barrier behind the statistics write.
        committed = self.hass.loop.create_future()
        recorder.queue_task(SynchronizeTask(committed))
        await committed
        written = await recorder.async_add_executor_job(
            statistics_during_period,
            self.hass,
            changes[0]["start"],
            None,
            {statistic_id},
            "hour",
            units,
            {"state", "sum"},
        )
        verified = {
            utc_datetime(row.get("start")): row for row in written.get(statistic_id, [])
        }
        for row in changes:
            actual = verified.get(row["start"], {})
            for key in ("state", "sum"):
                value = actual.get(key)
                expected = row.get(key)
                if expected is None:
                    message = f"Missing expected statistics value for {key}"
                    raise ValueError(message)
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or abs(value - expected) > STATISTICS_TOLERANCE
                ):
                    self.status["verification_error"] = {
                        "start": row["start"].isoformat(),
                        "field": key,
                        "expected": expected,
                        "received": (
                            str(value)
                            if isinstance(value, float) and not math.isfinite(value)
                            else value
                        ),
                    }
                    message = (
                        f"Recorder read-back differs at {row['start'].isoformat()} "
                        f"for {key}: expected {expected}, received {value}; "
                        "batch retained for retry, checkpoint not advanced"
                    )
                    raise RuntimeError(message)
        self.status.pop("verification_error", None)


async def async_setup_statistics_import(
    hass: HomeAssistant,
    api: Any,
    coordinator: OctopusDataCoordinator,
    account_numbers: list[str],
    entry: ConfigEntry,
) -> StatisticsReconciler:
    """Start in the background; pagination must not delay integration setup."""
    reconciler = StatisticsReconciler(
        hass, api, coordinator, account_numbers, entry.entry_id
    )
    await reconciler.async_load()
    entry.async_on_unload(coordinator.async_add_listener(reconciler.schedule))
    entry.async_on_unload(reconciler.stop)
    if coordinator.data:
        reconciler.schedule()
    return reconciler
