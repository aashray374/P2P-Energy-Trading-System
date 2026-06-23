"""
matching_engine.py  —  Phase 2: Matching Engine
Pairs sellers with buyers for each trading interval using a scored priority
queue that balances reputation with anti-starvation fairness.

Algorithm
---------
1. Score every active seller and buyer:

       score = α × reputation + β × normalised_wait_time

   α + β = 1  (default α=0.7, β=0.3)
   wait_time is normalised to [0,1] across participants in this interval.

2. Sort sellers descending by score (best sellers first).
   Sort buyers  descending by score (most-deserving buyers first).

3. Greedy one-pass matching:
   For each seller (in order), walk the buyer list and fill as much demand
   as supply allows. A single seller may partially fill multiple buyers;
   a single buyer may receive from multiple sellers.

4. Produce a list of TradeProposal objects (before congestion check).

Anti-starvation guarantee
-------------------------
Because wait_time raises a peer's score each interval they sit out, a
low-reputation peer will eventually reach the front of the queue.
The exact crossover depends on α/β and the interval gap.

Example (α=0.7, β=0.3, max_wait=10):
  rep=0.40, wait=0  → score = 0.28
  rep=0.40, wait=5  → score = 0.28 + 0.15 = 0.43
  rep=0.95, wait=0  → score = 0.665
  rep=0.95, wait=2  → score = 0.665 + 0.06 = 0.725

  The low-rep peer overtakes the high-rep peer at ≈ wait=8 (2.4 h).

Public API
----------
TradeProposal       : proposed trade before congestion/blockchain steps
MatchResult         : output bundle from one interval's matching pass
MatchingEngine      : call .match() each interval
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ── trade proposal ─────────────────────────────────────────────────────────────

@dataclass
class TradeProposal:
    """
    A matched trade pair produced by the matching engine.
    Still needs congestion approval before becoming a live trade.

    Fields
    ------
    proposal_id     : unique string identifier
    seller_id       : agent ID of the seller (producer)
    buyer_id        : agent ID of the buyer  (consumer)
    seller_bus      : IEEE 14-Bus bus number of seller
    buyer_bus       : IEEE 14-Bus bus number of buyer
    energy_mw       : proposed energy amount (MW)
    price_per_mwh   : agreed price from pricing engine ($/MWh)
    seller_score    : matching score of seller (for logging)
    buyer_score     : matching score of buyer  (for logging)
    """
    proposal_id:    str
    seller_id:      int
    buyer_id:       int
    seller_bus:     int
    buyer_bus:      int
    energy_mw:      float
    price_per_mwh:  float
    seller_score:   float
    buyer_score:    float

    @property
    def trade_value(self) -> float:
        return round(self.energy_mw * self.price_per_mwh, 6)

    def __repr__(self) -> str:
        return (
            f"TradeProposal({self.proposal_id[:8]}, "
            f"seller={self.seller_id}→buyer={self.buyer_id}, "
            f"{self.energy_mw:.3f}MW @ ${self.price_per_mwh:.2f}/MWh, "
            f"value=${self.trade_value:.2f})"
        )


# ── match result ───────────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    """
    Full output of one interval's matching pass.

    Fields
    ------
    proposals           : list of TradeProposal (unfiltered by congestion)
    unmatched_sellers   : {agent_id → remaining_supply_mw}
    unmatched_buyers    : {agent_id → remaining_demand_mw}
    seller_scores       : {agent_id → score} (for logging/analytics)
    buyer_scores        : {agent_id → score} (for logging/analytics)
    total_matched_mw    : sum of all proposed energy
    match_rate          : fraction of total demand that was matched [0,1]
    """
    proposals:          List[TradeProposal]
    unmatched_sellers:  Dict[int, float]
    unmatched_buyers:   Dict[int, float]
    seller_scores:      Dict[int, float]
    buyer_scores:       Dict[int, float]
    total_matched_mw:   float
    match_rate:         float

    def __repr__(self) -> str:
        return (
            f"MatchResult(proposals={len(self.proposals)}, "
            f"matched={self.total_matched_mw:.2f}MW, "
            f"rate={self.match_rate:.1%})"
        )


# ── internal peer snapshot ────────────────────────────────────────────────────

@dataclass
class _PeerSnap:
    """Lightweight working copy used during matching to track remaining supply/demand."""
    agent_id:   int
    bus:        int
    reputation: float
    wait:       int
    energy_mw:  float   # remaining supply (seller) or demand (buyer)
    score:      float = field(default=0.0)


# ── matching engine ───────────────────────────────────────────────────────────

class MatchingEngine:
    """
    Greedy reputation+anti-starvation matching engine.

    Parameters
    ----------
    alpha   : weight for reputation in score [0, 1]  (default 0.7)
    beta    : weight for wait time in score [0, 1]   (default 0.3)
    min_trade_mw : minimum trade size to emit (default 0.001 MW)

    alpha + beta should equal 1.0 (enforced).
    """

    MIN_TRADE_MW = 0.001   # ignore micro-trades below 1 kW

    def __init__(
        self,
        alpha: float = 0.70,
        beta:  float = 0.30,
        min_trade_mw: float = 0.001,
    ) -> None:
        if abs(alpha + beta - 1.0) > 1e-9:
            raise ValueError(f"alpha + beta must equal 1.0, got {alpha + beta}")
        self.alpha = alpha
        self.beta  = beta
        self.min_trade_mw = min_trade_mw

    # ── public ────────────────────────────────────────────────────────────────

    def match(
        self,
        seller_supply:      Dict[int, float],           # agent_id → MW
        buyer_demand:       Dict[int, float],            # agent_id → MW
        seller_bus:         Dict[int, int],              # agent_id → bus
        buyer_bus:          Dict[int, int],              # agent_id → bus
        seller_reputations: Dict[int, float],
        buyer_reputations:  Dict[int, float],
        seller_waits:       Dict[int, int],              # intervals since last trade
        buyer_waits:        Dict[int, int],
        price_per_mwh:      float,
        suspended_ids:      Optional[List[int]] = None,
    ) -> MatchResult:
        """
        Run one interval's matching pass.

        Parameters
        ----------
        seller_supply       : available energy per seller (MW)
        buyer_demand        : required energy per buyer  (MW)
        seller_bus / buyer_bus : bus assignments for path routing
        seller_reputations / buyer_reputations : current reputation scores
        seller_waits / buyer_waits : intervals since last trade (anti-starvation)
        price_per_mwh       : cleared price from PricingEngine
        suspended_ids       : agent IDs to exclude entirely

        Returns
        -------
        MatchResult
        """
        excluded = set(suspended_ids or [])

        # Build working snapshots
        sellers = [
            _PeerSnap(
                agent_id=aid,
                bus=seller_bus.get(aid, 0),
                reputation=seller_reputations.get(aid, 0.75),
                wait=seller_waits.get(aid, 0),
                energy_mw=mw,
            )
            for aid, mw in seller_supply.items()
            if aid not in excluded and mw > self.min_trade_mw
        ]

        buyers = [
            _PeerSnap(
                agent_id=aid,
                bus=buyer_bus.get(aid, 0),
                reputation=buyer_reputations.get(aid, 0.75),
                wait=buyer_waits.get(aid, 0),
                energy_mw=mw,
            )
            for aid, mw in buyer_demand.items()
            if aid not in excluded and mw > self.min_trade_mw
        ]

        if not sellers or not buyers:
            return MatchResult(
                proposals=[],
                unmatched_sellers=dict(seller_supply),
                unmatched_buyers=dict(buyer_demand),
                seller_scores={},
                buyer_scores={},
                total_matched_mw=0.0,
                match_rate=0.0,
            )

        # Score and sort
        self._score_peers(sellers)
        self._score_peers(buyers)
        sellers.sort(key=lambda p: p.score, reverse=True)
        buyers.sort(key=lambda p:  p.score, reverse=True)

        seller_scores = {s.agent_id: round(s.score, 4) for s in sellers}
        buyer_scores  = {b.agent_id: round(b.score, 4) for b in buyers}

        # Greedy matching
        proposals: List[TradeProposal] = []
        buyer_idx = 0

        for seller in sellers:
            while buyer_idx < len(buyers) and seller.energy_mw > self.min_trade_mw:
                buyer = buyers[buyer_idx]

                if buyer.energy_mw <= self.min_trade_mw:
                    buyer_idx += 1
                    continue

                traded_mw = min(seller.energy_mw, buyer.energy_mw)

                proposals.append(TradeProposal(
                    proposal_id=uuid.uuid4().hex,
                    seller_id=seller.agent_id,
                    buyer_id=buyer.agent_id,
                    seller_bus=seller.bus,
                    buyer_bus=buyer.bus,
                    energy_mw=round(traded_mw, 6),
                    price_per_mwh=price_per_mwh,
                    seller_score=seller.score,
                    buyer_score=buyer.score,
                ))

                seller.energy_mw -= traded_mw
                buyer.energy_mw  -= traded_mw

                if buyer.energy_mw <= self.min_trade_mw:
                    buyer_idx += 1

        # Residuals
        unmatched_sellers = {
            s.agent_id: round(s.energy_mw, 6)
            for s in sellers
            if s.energy_mw > self.min_trade_mw
        }
        unmatched_buyers = {
            b.agent_id: round(b.energy_mw, 6)
            for b in buyers
            if b.energy_mw > self.min_trade_mw
        }

        total_matched = sum(p.energy_mw for p in proposals)
        total_demand  = sum(buyer_demand.values())
        match_rate    = total_matched / total_demand if total_demand > 0 else 0.0

        return MatchResult(
            proposals=proposals,
            unmatched_sellers=unmatched_sellers,
            unmatched_buyers=unmatched_buyers,
            seller_scores=seller_scores,
            buyer_scores=buyer_scores,
            total_matched_mw=round(total_matched, 6),
            match_rate=round(match_rate, 5),
        )

    # ── internal ──────────────────────────────────────────────────────────────

    def _score_peers(self, peers: List[_PeerSnap]) -> None:
        """
        Compute and set .score for each peer in-place.

        Score = α × reputation + β × normalised_wait

        Wait is normalised to [0, 1] across this peer group so the
        anti-starvation term never overwhelms reputation entirely.
        """
        if not peers:
            return

        max_wait = max(p.wait for p in peers)

        for peer in peers:
            norm_wait = peer.wait / max_wait if max_wait > 0 else 0.0
            peer.score = (
                self.alpha * peer.reputation
                + self.beta  * norm_wait
            )

    # ── convenience ───────────────────────────────────────────────────────────

    def starvation_report(
        self,
        buyer_waits: Dict[int, int],
        threshold_intervals: int = 6,
    ) -> List[Tuple[int, int]]:
        """
        Return list of (agent_id, wait_intervals) for buyers who have not
        traded for >= threshold_intervals (default 3 hours at 30-min slots).
        Useful for alerting / logging.
        """
        return [
            (aid, w)
            for aid, w in buyer_waits.items()
            if w >= threshold_intervals
        ]
