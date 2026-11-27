from src.strategies.base import BaseStrategy, QueryContext
from src.strategies.random import RandomStrategy
from src.strategies.entropy import EntropyStrategy
from src.strategies.coreset import CoreSetStrategy
from src.strategies.cec import CECStrategy
from src.strategies.novamix import NovaMixStrategy
from src.strategies.rrcec import RRCECStrategy
from src.strategies.badge import BadgeStrategy
from src.strategies.alfamix import ALFAMixStrategy
from src.strategies.gcnal import GCNALStrategy
from src.strategies.cb import CBStrategy
from src.strategies.cbsq import CBSQStrategy
from src.strategies.codal import CoDALStrategy
from src.strategies.pcb import PCBStrategy

STRATEGY_REGISTRY = {
    "random": RandomStrategy,
    "entropy": EntropyStrategy,
    "coreset": CoreSetStrategy,
    "cec": CECStrategy,
    "novamix": NovaMixStrategy,
    "rrcec": RRCECStrategy,
    "badge": BadgeStrategy,
    "alfamix": ALFAMixStrategy,
    "gcnal": GCNALStrategy,
    "cb": CBStrategy,
    "cbsq": CBSQStrategy,
    "codal": CoDALStrategy,
    "pcb": PCBStrategy,
}


def build_strategy(name: str, cfg) -> BaseStrategy:
    name = name.lower()
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name](cfg)
