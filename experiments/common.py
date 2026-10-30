"""Deneylerde ortak kullanılan örnek tanımları (tüm deneyler aynı örnekleri görsün)."""
from __future__ import annotations

from src.classical import Config
from src.instances import (load_darlan_zone, load_mdrp, random_subinstances,
                           scale_zone_to_instance, subinstance, with_threats)

# n21-k2 içinden formdaki 6 düğümlü örnek ve onun küçük parçaları
NAMED = {
    "4d": [4, 17, 20],
    "5d": [4, 8, 17, 20],
    "6d": [4, 8, 17, 18, 20],
}
LEVEL_CFG = {
    "distance": Config("distance"),
    "threat": Config("threat"),
    "energy": Config("energy"),                       # tehdit cezası + enerji
    "energy_nothreat": Config("energy", threat_weight=0.0),
}


def with_zone(inst, zone_file="terrainStruct_c_70_40_nofly.mat"):
    z, b = load_darlan_zone(zone_file)
    return with_threats(inst, [scale_zone_to_instance(z, b, inst)])


def named_instance(key: str):
    full = load_mdrp("MDRP-P-n21-k2")
    return with_zone(subinstance(full, NAMED[key], f"n21k2-{key}"))


def random_instances(n_customers: int, count: int = 5, seed: int = 2026):
    full = load_mdrp("MDRP-P-n21-k2")
    return [with_zone(i) for i in random_subinstances(full, n_customers, count, seed)]
