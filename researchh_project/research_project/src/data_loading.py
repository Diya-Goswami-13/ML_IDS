"""Dataset loaders with schema validation. NSL-KDD is executed in this project; the CICIDS2017 loader is implemented and
unit-tested on a synthetic fixture only (the real files were not reachable when this was built)."""
from __future__ import annotations
import hashlib, logging, pathlib
from typing import Iterable
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
NSL_FEATURES = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot",
 "num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations","num_shells",
 "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
 "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
 "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
 "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate"]
NSL_COLUMNS = NSL_FEATURES + ["label_name", "difficulty"]
NSL_CATEGORICAL = ["protocol_type", "service", "flag"]
_FAMILIES = {
 "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb",
 "Probe": "satan ipsweep nmap portsweep mscan saint",
 "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named",
 "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps"}
NSL_FAMILY = {a: fam for fam, names in _FAMILIES.items() for a in names.split()}
NSL_FAMILY["normal"] = "normal"


class SchemaError(ValueError):
    """Raised when a dataframe does not match the expected schema."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def validate_columns(df: pd.DataFrame, required: Iterable[str], where: str = "input") -> None:
    missing = [c for c in required if c not in df.columns]
    if missing: raise SchemaError(f"{where}: missing required columns {missing[:8]}{'...' if len(missing) > 8 else ''}")


def _load_nsl_file(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=NSL_COLUMNS)
    unknown = sorted(set(df["label_name"]) - set(NSL_FAMILY))
    if unknown: raise SchemaError(f"{path}: unmapped attack labels {unknown}")
    df["family"] = df["label_name"].map(NSL_FAMILY)
    df["y"] = (df["label_name"] != "normal").astype(np.int8)       # 1 = malicious (positive class)
    return df


def load_nsl_kdd(train_path, test_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = _load_nsl_file(train_path), _load_nsl_file(test_path)
    log.info("NSL-KDD train %s (attack %.3f) | test %s (attack %.3f)", tr.shape, tr.y.mean(), te.shape, te.y.mean())
    return tr, te


def overlap_report(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict:
    """Exact duplicate analysis on feature vectors (labels excluded)."""
    ktr, kte = (pd.util.hash_pandas_object(d[features], index=False) for d in (train, test))
    return {"train_rows": len(train), "train_internal_duplicates": int(ktr.duplicated().sum()), "test_rows": len(test),
            "test_internal_duplicates": int(kte.duplicated().sum()), "test_rows_also_in_train": int(kte.isin(set(ktr.tolist())).sum())}


# ---------------------------------------------------------------------------------------- CICIDS2017
CIC_LABEL = "Label"
CIC_DROP = ["Fwd Header Length.1", "Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp"]
CIC_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def _cic_family(label: str) -> str:
    l = label.strip().lower()
    if l == "benign": return "benign"
    for key, fam in (("ddos", "DDoS"), ("dos", "DoS"), ("portscan", "Probe"), ("patator", "BruteForce"), ("bot", "Botnet"),
                     ("web attack", "WebAttack"), ("infiltration", "Infiltration"), ("heartbleed", "DoS")):
        if key in l: return fam
    return "Other"


def load_cicids2017(directory, max_rows_per_file: int | None = None) -> pd.DataFrame:
    """Load MachineLearningCVE CSVs. Adds y (1=attack), family, capture_day (group/chronology key). inf -> NaN (imputed later,
    inside the pipeline); header whitespace stripped; host-identifying columns dropped. NOT executed on real data here."""
    files = sorted(pathlib.Path(directory).glob("*.csv"))
    if not files: raise FileNotFoundError(f"No CICIDS2017 CSV files in {directory}. See data/README.md.")
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="latin1", nrows=max_rows_per_file, skipinitialspace=True)
        d.columns = [c.strip() for c in d.columns]; validate_columns(d, [CIC_LABEL], str(f))
        d["capture_day"] = next((x for x in CIC_DAYS if x.lower() in f.name.lower()), "unknown"); parts.append(d)
    df = pd.concat(parts, ignore_index=True).drop(columns=lambda_cols(parts[0], CIC_DROP), errors="ignore")
    df[CIC_LABEL] = df[CIC_LABEL].astype(str).str.replace("\ufffd", "-", regex=False).str.strip()
    df["family"] = df[CIC_LABEL].map(_cic_family); df["y"] = (df[CIC_LABEL].str.lower() != "benign").astype(np.int8)
    num = df.select_dtypes("number").columns; df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def lambda_cols(df: pd.DataFrame, names: list[str]) -> list[str]:
    return [c for c in names if c in df.columns]
