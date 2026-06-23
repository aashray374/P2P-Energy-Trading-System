"""
market_engine.py  —  Phase 2: Market Engine (Orchestrator)
Runs one complete 30-minute trading interval by calling the three sub-engines
in the correct sequence and returning a structured IntervalResult.

Sequence per interval
---------------------
1. Reset grid flows (start of interval)
2. PricingEngine.compute()      → PricingResult
3. MatchingEngine.match()       → MatchResult
4. CongestionEngine.check()     → CongestionReport
5. Package everything into IntervalResult

The MarketEngine owns no persistent state beyond its sub-engine configs.
All peer state (reputation, wallet, wait counters) lives in PeerRegistry
and is updated by the caller (Phase 3 / simulation loop) after settlement.

Public API
----------
IntervalResult  : complete output of one 30-minute market interval
MarketEngine    : call .run_interval() each interval
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from .pricing_engine    import PricingEngine, PricingResult
from .matching_engine   import MatchingEngine, MatchResult, TradeProposal
from .congestion_engine import CongestionEngine, CongestionReport, CongestionResult


# ── interval result ───────────────────────────────────────────────────────────

@dataclass
class IntervalResult:
    """
    Complete output of one 30-minute trading interval.

    Fields
    ------
    timestamp           : interval start (from DatasetSnapshot)
    pricing             : PricingResult
    matching            : MatchResult   (all proposed trades, pre-congestion)
    congestion          : CongestionReport (final approved trades)
    approved_trades     : list of CongestionResult where is_approved == True
    interval_stats      : summary dict for logging/dashboard
    """
    timestamp:          datetime
    pricing:            PricingResult
    matching:           MatchResult
    congestion:         CongestionReport
    approved_trades:    List[CongestionResult]

    @property
    def interval_stats(self) -> Dict:
        return {
            "timestamp":            self.timestamp.isoformat(),
            "market_state":         self.pricing.market_state,
            "raw_sdr":              self.pricing.raw_sdr,
            "effective_sdr":        self.pricing.effective_sdr,
            "base_price":           self.pricing.base_price,
            "export_ref":           self.pricing.export_price,
            "import_ref":           self.pricing.import_price,
            "proposals_generated":  len(self.matching.proposals),
            "match_rate":           self.matching.match_rate,
            "total_matched_mw":     self.matching.total_matched_mw,
            "approved_trades":      self.congestion.approved_count,
            "reduced_trades":       self.congestion.reduced_count,
            "rejected_trades":      self.congestion.rejected_count,
            "same_bus_trades":      self.congestion.same_bus_count,
            "total_approved_mw":    self.congestion.total_approved_mw,
            "congested_lines":      len(self.congestion.congested_lines),
        }

    def __repr__(self) -> str:
        s = self.interval_stats
        return (
            f"IntervalResult({s['timestamp']}, "
            f"state={s['market_state']}, "
            f"price=${s['base_price']:.2f}, "
            f"matched={s['total_matched_mw']:.2f}MW, "
            f"approved={s['approved_trades']})"
        )


# ── market engine ─────────────────────────────────────────────────────────────

class MarketEngine:
    """
    Top-level orchestrator for one trading interval.

    Parameters
    ----------
    pricing_engine      : PricingEngine instance
    matching_engine     : MatchingEngine instance
    congestion_engine   : CongestionEngine instance

    All three sub-engines are injected so you can tune their parameters
    independently without subclassing.
    """

    def __init__(
        self,
        pricing_engine:     PricingEngine,
        matching_engine:    MatchingEngine,
        congestion_engine:  CongestionEngine,
    ) -> None:
        self.pricing    = pricing_engine
        self.matching   = matching_engine
        self.congestion = congestion_engine

    # ── public ────────────────────────────────────────────────────────────────

    def run_interval(
        self,
        timestamp:      datetime,
        snapshot,                               # DatasetSnapshot
        registry,                               # PeerRegistry
    ) -> IntervalResult:
        """
        Execute one full 30-minute trading interval.

        Parameters
        ----------
        timestamp   : interval start datetime
        snapshot    : DatasetSnapshot for this interval (supply, demand, prices)
        registry    : PeerRegistry (read-only here; Phase 3 does the writes)

        Returns
        -------
        IntervalResult
        """
        # ── 1. Collect active participants ────────────────────────────────────
        active_producers = registry.active_producers()
        active_consumers = registry.active_consumers()

        # Map agent_id → supply available this interval (from snapshot)
        seller_supply: Dict[int, float] = {}
        for p in active_producers:
            supply = snapshot.producer_supply.get(p.agent_id, 0.0)
            if supply > 0:
                seller_supply[p.agent_id] = supply

        # Map agent_id → demand this interval (from snapshot)
        buyer_demand: Dict[int, float] = {}
        for c in active_consumers:
            demand = snapshot.consumer_demand.get(c.agent_id, 0.0)
            if demand > 0:
                buyer_demand[c.agent_id] = demand

        # ── 2. Pricing ────────────────────────────────────────────────────────
        consumer_reps = {
            c.agent_id: c.reputation for c in active_consumers
        }
        pricing_result = self.pricing.compute(
            total_supply_mw=sum(seller_supply.values()),
            consumer_demand=buyer_demand,
            export_price=snapshot.export_price,
            import_price=snapshot.import_price,
            consumer_reputations=consumer_reps,
        )

        # ── 3. Matching ───────────────────────────────────────────────────────
        seller_bus  = {p.agent_id: p.bus for p in active_producers}
        buyer_bus   = {c.agent_id: c.bus for c in active_consumers}
        seller_reps = {p.agent_id: p.reputation for p in active_producers}
        seller_waits = {p.agent_id: p.intervals_since_trade for p in active_producers}
        buyer_waits  = {c.agent_id: c.intervals_since_trade for c in active_consumers}

        suspended_ids = [
            p.agent_id for p in registry
            if p.suspended
        ]

        match_result = self.matching.match(
            seller_supply=seller_supply,
            buyer_demand=buyer_demand,
            seller_bus=seller_bus,
            buyer_bus=buyer_bus,
            seller_reputations=seller_reps,
            buyer_reputations=consumer_reps,
            seller_waits=seller_waits,
            buyer_waits=buyer_waits,
            price_per_mwh=pricing_result.base_price,
            suspended_ids=suspended_ids,
        )

        # ── 4. Congestion ─────────────────────────────────────────────────────
        congestion_report = self.congestion.check(
            proposals=match_result.proposals,
            seller_reputations=seller_reps,
            buyer_reputations=consumer_reps,
        )

        approved_trades = congestion_report.approved_proposals()

        # ── 5. Return ─────────────────────────────────────────────────────────
        return IntervalResult(
            timestamp=timestamp,
            pricing=pricing_result,
            matching=match_result,
            congestion=congestion_report,
            approved_trades=approved_trades,
        )

    # ── convenience factory ───────────────────────────────────────────────────

    @classmethod
    def build_default(cls, grid) -> "MarketEngine":
        """
        Build a MarketEngine with sensible default parameters.

        Parameters
        ----------
        grid : GridGraph instance from build_grid_graph()

        Returns
        -------
        MarketEngine ready to use
        """
        return cls(
            pricing_engine=PricingEngine(
                gamma=0.10,       # 10 % max reputation price shift
                sdr_cap=2.0,
                sdr_floor=0.5,
            ),
            matching_engine=MatchingEngine(
                alpha=0.70,       # 70 % weight on reputation
                beta=0.30,        # 30 % weight on wait time (anti-starvation)
                min_trade_mw=0.001,
            ),
            congestion_engine=CongestionEngine(
                grid=grid,
                rep_advantage=0.20,   # max 20 % reallocation advantage for high-rep peers
                min_trade_mw=0.001,
            ),
        )
