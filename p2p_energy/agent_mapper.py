"""
agent_mapper.py  —  Phase 1: Agent Mapper
Maps every AgentData row to a rich Peer object with wallet, reputation,
stake balance, and trade history. The Peer object is the single source of
truth for a participant throughout the simulation.

Public API
----------
Peer            : dataclass representing one simulation participant
PeerRegistry    : dict-like store; build_registry() is the main entry point
build_registry(): reads AgentData.csv → returns a populated PeerRegistry
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import pandas as pd

from .csv_loader import load_agent_data


# ── enumerations ─────────────────────────────────────────────────────────────

class AgentType(str, Enum):
    CONSUMER    = "Consumer"
    PRODUCER    = "Producer"
    GRID        = "Grid"

class EnergySource(str, Enum):
    WIND        = "Wind"
    SOLAR       = "Solar"
    GAS         = "Gas"
    COAL        = "Coal"
    GRID        = "Grid"
    NA          = "-"           # consumers

class Community(int, Enum):
    """IEEE 14-Bus communities defined in AgentData."""
    ONE         = 1
    TWO         = 2
    THREE       = 3
    GRID        = -1            # agent 20 has no community


# ── reputation constants ──────────────────────────────────────────────────────

REP_INIT            =  0.75    # starting reputation for all peers
REP_MIN             =  0.0
REP_MAX             =  1.0

REP_DELTA_SUCCESS   = +0.01    # successful trade
REP_DELTA_TIMEOUT   = -0.02    # trade expired without action
REP_DELTA_FAIL_DLVR = -0.10    # confirmed failed delivery
REP_DELTA_FRAUD     = -0.20    # detected fraud
REP_SUSPENSION_THRESHOLD = 0.10  # reputation below this → suspended

# ── wallet constants ──────────────────────────────────────────────────────────

INITIAL_WALLET_TOKENS = 1_000.0   # tokens issued to every peer at start
STAKE_RATE            = 0.10      # stake = 10 % of trade value


# ── trade-history record ──────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    """Lightweight record appended to a peer's history after every trade."""
    trade_id:       str
    timestamp:      datetime
    role:           str         # "seller" or "buyer"
    counterpart_id: int         # agent ID of the other peer
    energy_mw:      float
    price_per_mwh:  float
    success:        bool

    @property
    def value(self) -> float:
        return self.energy_mw * self.price_per_mwh


# ── core Peer dataclass ───────────────────────────────────────────────────────

@dataclass
class Peer:
    """
    Represents one simulation participant (consumer, producer, or grid).

    Attributes derived from dataset
    --------------------------------
    agent_id        : integer 1-20 matching AgentData.Agent
    agent_type      : Consumer / Producer / Grid
    energy_source   : Wind / Solar / Gas / Coal / Grid / NA
    bus             : IEEE 14-Bus bus number (1-14)
    community       : community group (1, 2, 3, or -1 for grid)
    pmin / pmax     : min/max power (MW)
    a_cost / b_cost : cost curve coefficients (producers only)

    Runtime state
    -------------
    wallet_address  : unique hex string (simulates blockchain address)
    wallet_balance  : token balance (float)
    stake_locked    : tokens currently locked as stake
    reputation      : float in [0.0, 1.0]
    suspended       : True if reputation fell below threshold
    intervals_since_trade : number of intervals since last successful trade
                            (used by matching engine for anti-starvation)
    trade_history   : chronological list of TradeRecord
    """

    # — from dataset —
    agent_id:       int
    agent_type:     AgentType
    energy_source:  EnergySource
    bus:            int
    community:      Community
    pmin:           float
    pmax:           float
    a_cost:         float           # $/MW²  (0 for renewables)
    b_cost:         float           # $/MW   (0 for renewables)

    # — runtime state (with defaults) —
    wallet_address:         str   = field(default_factory=lambda: "0x" + uuid.uuid4().hex[:40])
    wallet_balance:         float = field(default=INITIAL_WALLET_TOKENS)
    stake_locked:           float = field(default=0.0)
    reputation:             float = field(default=REP_INIT)
    suspended:              bool  = field(default=False)
    intervals_since_trade:  int   = field(default=0)
    trade_history:          List[TradeRecord] = field(default_factory=list)

    # — convenience —
    @property
    def is_consumer(self) -> bool:
        return self.agent_type == AgentType.CONSUMER

    @property
    def is_producer(self) -> bool:
        return self.agent_type == AgentType.PRODUCER

    @property
    def is_grid(self) -> bool:
        return self.agent_type == AgentType.GRID

    @property
    def available_balance(self) -> float:
        """Spendable tokens (excludes locked stake)."""
        return self.wallet_balance - self.stake_locked

    # ── reputation update ─────────────────────────────────────────────────────

    def update_reputation(self, delta: float) -> None:
        """
        Apply a reputation delta, clamp to [0, 1], and check for suspension.
        Repeated fraud (suspension threshold breached) sets suspended = True.
        """
        self.reputation = max(REP_MIN, min(REP_MAX, self.reputation + delta))
        if self.reputation <= REP_SUSPENSION_THRESHOLD:
            self.suspended = True

    # ── stake management ──────────────────────────────────────────────────────

    def lock_stake(self, trade_value: float) -> float:
        """
        Lock the required stake for a trade.
        Returns the amount locked, or 0.0 if insufficient balance.
        """
        required = round(trade_value * STAKE_RATE, 6)
        if self.available_balance < required:
            return 0.0
        self.stake_locked += required
        return required

    def release_stake(self, amount: float) -> None:
        """Release stake back to available balance after trade completes."""
        self.stake_locked = max(0.0, self.stake_locked - amount)

    def slash_stake(self, amount: float) -> float:
        """
        Slash (burn) stake on fraud/failure.
        Returns the amount actually slashed.
        """
        slash = min(amount, self.stake_locked)
        self.stake_locked  -= slash
        self.wallet_balance -= slash
        return slash

    # ── payment ───────────────────────────────────────────────────────────────

    def debit(self, amount: float) -> bool:
        """Deduct tokens from available balance. Returns False if insufficient."""
        if self.available_balance < amount:
            return False
        self.wallet_balance -= amount
        return True

    def credit(self, amount: float) -> None:
        """Add tokens to wallet balance."""
        self.wallet_balance += amount

    # ── trade history ─────────────────────────────────────────────────────────

    def record_trade(self, record: TradeRecord) -> None:
        self.trade_history.append(record)
        if record.success:
            self.intervals_since_trade = 0
            self.update_reputation(REP_DELTA_SUCCESS)
        else:
            self.update_reputation(REP_DELTA_FAIL_DLVR)

    def tick_no_trade(self) -> None:
        """Call each interval when this peer did not trade; increments wait counter."""
        self.intervals_since_trade += 1

    # ── display ───────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "SUSPENDED" if self.suspended else f"rep={self.reputation:.2f}"
        return (
            f"Peer(id={self.agent_id}, {self.agent_type.value}, "
            f"bus={self.bus}, {status}, "
            f"balance={self.wallet_balance:.1f}T)"
        )


# ── registry ──────────────────────────────────────────────────────────────────

class PeerRegistry:
    """
    Dict-like store of all Peer objects.

    Usage
    -----
    registry = build_registry()
    peer = registry[5]               # by agent_id
    consumers = registry.consumers   # list of Peer
    producers = registry.producers   # list of Peer
    """

    def __init__(self, peers: List[Peer]) -> None:
        self._store: Dict[int, Peer] = {p.agent_id: p for p in peers}

    # — access —

    def __getitem__(self, agent_id: int) -> Peer:
        return self._store[agent_id]

    def __contains__(self, agent_id: int) -> bool:
        return agent_id in self._store

    def __iter__(self):
        return iter(self._store.values())

    def __len__(self) -> int:
        return len(self._store)

    def get(self, agent_id: int) -> Optional[Peer]:
        return self._store.get(agent_id)

    @property
    def consumers(self) -> List[Peer]:
        return [p for p in self._store.values() if p.is_consumer]

    @property
    def producers(self) -> List[Peer]:
        return [p for p in self._store.values() if p.is_producer]

    @property
    def grid(self) -> Optional[Peer]:
        candidates = [p for p in self._store.values() if p.is_grid]
        return candidates[0] if candidates else None

    @property
    def active(self) -> List[Peer]:
        """All non-suspended peers."""
        return [p for p in self._store.values() if not p.suspended]

    def active_consumers(self) -> List[Peer]:
        return [p for p in self.consumers if not p.suspended]

    def active_producers(self) -> List[Peer]:
        return [p for p in self.producers if not p.suspended]

    # — bulk ops —

    def tick_all(self, trading_agent_ids: List[int]) -> None:
        """
        At the end of each interval, increment wait counters for peers
        that did NOT trade this interval.
        """
        for peer in self._store.values():
            if peer.agent_id not in trading_agent_ids:
                peer.tick_no_trade()

    def summary(self) -> pd.DataFrame:
        """Return a DataFrame snapshot of all peer states (useful for logging)."""
        rows = []
        for p in self._store.values():
            rows.append({
                "agent_id":    p.agent_id,
                "type":        p.agent_type.value,
                "bus":         p.bus,
                "reputation":  round(p.reputation, 4),
                "balance":     round(p.wallet_balance, 2),
                "stake_locked":round(p.stake_locked, 2),
                "suspended":   p.suspended,
                "wait":        p.intervals_since_trade,
                "trades":      len(p.trade_history),
            })
        return pd.DataFrame(rows).sort_values("agent_id").reset_index(drop=True)


# ── factory function ──────────────────────────────────────────────────────────

def _parse_community(value) -> Community:
    try:
        return Community(int(value))
    except (ValueError, TypeError):
        return Community.GRID


def _parse_energy_source(src: str) -> EnergySource:
    src = str(src).strip()
    try:
        return EnergySource(src)
    except ValueError:
        return EnergySource.NA


def build_registry(data_dir: Optional[str] = None) -> PeerRegistry:
    """
    Read AgentData.csv and return a fully initialised PeerRegistry.

    Every peer gets:
    - a unique wallet address
    - starting balance of INITIAL_WALLET_TOKENS
    - reputation REP_INIT
    - zero stake locked
    """
    agents = load_agent_data()

    peers: List[Peer] = []
    for _, row in agents.iterrows():
        agent_id   = int(row["Agent"])
        agent_type = AgentType(str(row["Type"]).strip())
        energy_src = _parse_energy_source(row["Energy"])
        bus        = int(row["Bus"])
        community  = _parse_community(row["Community"])

        pmin   = float(row["Pmin"])   if pd.notna(row["Pmin"])   else 0.0
        pmax   = float(row["Pmax"])   if pd.notna(row["Pmax"])   else 0.0
        a_cost = float(row["a_cost"]) if pd.notna(row["a_cost"]) else 0.0
        b_cost = float(row["b_cost"]) if pd.notna(row["b_cost"]) else 0.0

        peer = Peer(
            agent_id=agent_id,
            agent_type=agent_type,
            energy_source=energy_src,
            bus=bus,
            community=community,
            pmin=pmin,
            pmax=pmax,
            a_cost=a_cost,
            b_cost=b_cost,
        )
        peers.append(peer)

    return PeerRegistry(peers)
