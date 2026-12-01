"""Which version of the team dataset the team_* scripts use. Select with the TEAM_SET environment variable.
  v1 (default): ../Data           -> file prefix team_   -> tracker runs T01-T10
  v2          : ../Data-updated   -> file prefix team2_  -> tracker runs U01-U10   (64 affect controls, 30 locus quadruplets)"""
import os

SET = os.environ.get("TEAM_SET", "v1")
_CFG = {"v1": dict(prefix="team_", src="Data", rid="T", label="team dataset v1 (Data/)"),
        "v2": dict(prefix="team2_", src="Data-updated", rid="U", label="team dataset v2 (Data-updated/)")}
assert SET in _CFG, f"TEAM_SET must be one of {list(_CFG)}"
P = _CFG[SET]["prefix"]
SRC = _CFG[SET]["src"]
LABEL = _CFG[SET]["label"]


def rid(n):
    return f"{_CFG[SET]['rid']}{n}"
