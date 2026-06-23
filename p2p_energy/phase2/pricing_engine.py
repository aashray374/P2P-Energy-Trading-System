"""
pricing_engine.py  —  Phase 2: Dynamic Pricing Engine
Computes a market-clearing price for each 30-minute interval using the
Supply-Demand Ratio (SDR) and optionally reputation-weighted demand.

Design
------
Base price is derived from three reference points:
  • export_price   (seller floor — what producers earn on the open market)
  • import_price   (buyer ceiling — what consumers pay to import from grid)
  • SDR            (balance signal)

The market-clearing price slides between export and import depending on SDR:

    When SDR > 1  (excess supply)  → price drifts toward export_price
    When SDR < 1  (excess demand)  → price drifts toward import_price
    When SDR = 1  (balanced)       → price = midpoint

Reputation weighting (optional, γ parameter):
    Buyers with higher reputation signal "committed demand" that should be
    weighted heavier when sensing real scarcity. This produces a small upward
    price adjustment when trusted buyers dominate the demand side:

        effective_SDR = Σ(supply) / Σ(demand_i × reputation_weight_i)

    where reputation_weight_i = 1 + γ × (reputation_i − REP_BASELINE)
    REP_BASELINE = 0.75 (the starting reputation for all peers).

Public API
----------
PricingResult       : dataclass with all price components
PricingEngine       : stateless engine; call .compute() each interval
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

REP_BASELINE = 0.75   # peers start here; weight is neutral at this value


@dataclass(frozen=True)
class PricingResult:
    """
    All price components for one trading interval.

    Fields
    ------
    raw_sdr             : Total supply / Total demand (no reputation weighting)
    effective_sdr       : SDR after reputation-weighting demand (if enabled)
    base_price          : Market-clearing price derived from effective_sdr ($/MWh)
    export_price        : Reference export price for this interval ($/MWh)
    import_price        : Reference import price for this interval ($/MWh)
    price_floor         : Minimum price a seller will accept (= export_price)
    price_ceiling       : Maximum price a buyer will pay  (= import_price)
    market_state        : "oversupply" | "undersupply" | "balanced"
    reputation_premium  : Fraction of price lifted by reputation weighting (0‥1)
    """
    raw_sdr:            float
    effective_sdr:      float
    base_price:         float
    export_price:       float
    import_price:       float
    price_floor:        float
    price_ceiling:      float
    market_state:       str
    reputation_premium: float

    def __repr__(self) -> str:
        return (
            f"PricingResult(state={self.market_state}, "
            f"SDR={self.effective_sdr:.3f}, "
            f"price=${self.base_price:.2f}/MWh)"
        )


class PricingEngine:
    """
    Stateless pricing engine.  Call compute() each interval.

    Parameters
    ----------
    gamma       : reputation sensitivity [0, 1].  0 = pure SDR pricing.
                  0.10 is a reasonable default (10 % maximum price shift).
    sdr_cap     : cap on SDR before price hits floor (default 2.0)
    sdr_floor   : floor on SDR before price hits ceiling (default 0.5)
    """

    def __init__(
        self,
        gamma: float = 0.10,
        sdr_cap: float = 2.0,
        sdr_floor: float = 0.5,
    ) -> None:
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        self.gamma     = gamma
        self.sdr_cap   = sdr_cap
        self.sdr_floor = sdr_floor

    # ── public ────────────────────────────────────────────────────────────────

    def compute(
        self,
        total_supply_mw: float,
        consumer_demand: Dict[int, float],          # agent_id → demand MW
        export_price: float,
        import_price: float,
        consumer_reputations: Optional[Dict[int, float]] = None,
    ) -> PricingResult:
        """
        Compute market-clearing price for this interval.

        Parameters
        ----------
        total_supply_mw       : total available production this interval (MW)
        consumer_demand       : {agent_id → demand_mw} for all consumers
        export_price          : reference export price ($/MWh)
        import_price          : reference import price ($/MWh)
        consumer_reputations  : {agent_id → reputation [0,1]}.
                                If None or gamma=0, plain SDR is used.

        Returns
        -------
        PricingResult
        """
        total_demand = sum(consumer_demand.values())

        # Raw SDR (no reputation weighting)
        raw_sdr = (
            total_supply_mw / total_demand if total_demand > 0 else float("inf")
        )

        # Effective SDR — reputation-weighted demand
        effective_sdr, rep_premium = self._effective_sdr(
            total_supply_mw, consumer_demand, consumer_reputations, raw_sdr
        )

        # Base price from effective SDR
        base_price = self._sdr_to_price(effective_sdr, export_price, import_price)

        # Market state label
        if effective_sdr > 1.02:
            state = "oversupply"
        elif effective_sdr < 0.98:
            state = "undersupply"
        else:
            state = "balanced"

        return PricingResult(
            raw_sdr=round(raw_sdr, 5),
            effective_sdr=round(effective_sdr, 5),
            base_price=round(base_price, 4),
            export_price=export_price,
            import_price=import_price,
            price_floor=export_price,
            price_ceiling=import_price,
            market_state=state,
            reputation_premium=round(rep_premium, 6),
        )

    # ── internal ──────────────────────────────────────────────────────────────

    def _effective_sdr(
        self,
        supply: float,
        demand: Dict[int, float],
        reputations: Optional[Dict[int, float]],
        raw_sdr: float,
    ):
        """
        Compute reputation-weighted SDR.

        Each consumer's demand is scaled by:
            weight = 1 + γ × (reputation − REP_BASELINE)

        High-reputation consumers (>0.75) make demand look slightly larger
        → lower effective SDR → slight price increase (fair reward for trust).
        Low-reputation consumers make demand look smaller → higher effective SDR
        → slight price decrease (discourages gaming via fake low-rep accounts).

        Returns (effective_sdr, reputation_premium_fraction).
        """
        if self.gamma == 0.0 or not reputations or not demand:
            return raw_sdr, 0.0

        weighted_demand = 0.0
        for agent_id, dmw in demand.items():
            rep = reputations.get(agent_id, REP_BASELINE)
            weight = 1.0 + self.gamma * (rep - REP_BASELINE)
            weighted_demand += dmw * weight

        if weighted_demand <= 0:
            return raw_sdr, 0.0

        eff_sdr = supply / weighted_demand
        # reputation_premium: signed fraction of price shift attributable to rep
        premium = (raw_sdr - eff_sdr) / raw_sdr if raw_sdr > 0 else 0.0
        return eff_sdr, premium

    def _sdr_to_price(
        self,
        sdr: float,
        export_price: float,
        import_price: float,
    ) -> float:
        """
        Map SDR → price in [export_price, import_price].

        The spread is split linearly between sdr_floor and sdr_cap.
        Outside those bounds the price is clamped to the floor/ceiling.

        sdr ≥ sdr_cap  → base_price = export_price   (floor; sellers discount)
        sdr ≤ sdr_floor → base_price = import_price   (ceiling; buyers compete)
        between         → linear interpolation
        """
        spread = import_price - export_price
        if spread <= 0:
            # degenerate: return midpoint
            return (export_price + import_price) / 2.0

        # Clamp SDR to [sdr_floor, sdr_cap]
        sdr_clamped = max(self.sdr_floor, min(self.sdr_cap, sdr))

        # t = 1 when oversupplied (price → export), t = 0 when undersupplied (price → import)
        t = (sdr_clamped - self.sdr_floor) / (self.sdr_cap - self.sdr_floor)
        price = import_price - t * spread

        return max(export_price, min(import_price, price))
