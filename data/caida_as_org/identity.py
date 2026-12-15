"""Keep the CAIDA organization foreign key separate from RIR holder identity."""

from datetime import datetime

OPAQUE_POLICY_START = "20160203"


def identity_policy(as_of):
    value = str(as_of)
    if len(value) != 8 or not value.isdigit():
        raise ValueError("Identity classification needs a YYYYMMDD cutoff")
    datetime.strptime(value, "%Y%m%d")
    return "org_id" if value < OPAQUE_POLICY_START else "opaque"


def organization_id(asn, as_info):
    """Return only the key into the CAIDA organization table, never an opaque ID."""
    return as_info.get(str(asn), {}).get("org_id", "").strip()


def identity_key(asn, as_info, *, as_of=None):
    """Before2016-02-03 use org_id; thereafter only opaque, with no org fallback.

    Matching this key is an operational grouping, not certified corporate ownership
    or identical business roles. Missing identities never group unrelated ASNs.
    """
    record = as_info.get(str(asn), {})
    if not record:
        return "asn", str(asn)
    cutoff = (
        as_of
        or record.get("identity_as_of")
        or record.get("caida_snapshot")
        or record.get("ripe_snapshot")
    )
    if not cutoff:
        raise ValueError("Record lacks an identity cutoff; pass as_of explicitly for raw records")
    if identity_policy(cutoff) == "org_id":
        org = organization_id(asn, as_info)
        return ("org_id", org) if org else ("asn", str(asn))
    opaque = record.get("opaque_id", "").strip()
    registry = record.get("source", "").strip().upper()
    if opaque and registry and not record.get("opaque_id_conflict"):
        # The RIR format explicitly does not guarantee stability across versions.
        date = (
            record.get("ripe_snapshot", "")
            if record.get("opaque_id_source") == "ripe_extended"
            else record.get("caida_snapshot", "")
        )
        namespace = registry + (":" + date if date else "")
        return "opaque", namespace + ":" + opaque
    return "asn", str(asn)
