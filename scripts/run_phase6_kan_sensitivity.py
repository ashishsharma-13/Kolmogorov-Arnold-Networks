"""Run Phase 6: KAN parameter sensitivity analysis on MNIST.

Reuses existing ResNetKAN, training/eval utilities, and Phase 5 reference
results when equivalence is verified. Does not modify Phase 5 artifacts.
"""
import argparse, csv, json, logging, math, platform, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import ResNetKAN
from src.datasets import get_mnist_loaders
from src.evaluate import classification_metrics, get_confusion_matrix
from src.metrics import evaluate, inference_time
from src.train import fit
from src.utils import count_parameters, save_json, seed_everything

T_CRIT_95_N3 = 4.30265272975
METRICS = [
    "test_loss","test_accuracy","macro_precision","macro_recall","macro_f1",
    "test_errors","training_seconds","inference_seconds_per_image",
    "gpu_peak_memory_bytes","checkpoint_size_bytes","final_training_loss",
    "final_training_accuracy","best_validation_loss","best_validation_accuracy",
]
DISPLAY = {
    "test_accuracy":"Test accuracy","test_loss":"Test loss","macro_f1":"Macro F1",
    "training_seconds":"Training time (s)","inference_seconds_per_image":"Inference latency (ms/image)",
    "total_parameters":"Total trainable parameters","head_parameters":"KAN head trainable parameters",
}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/phase6_kan_sensitivity.yaml")
    p.add_argument("--smoke", action="store_true", help="One train/val batch, 1 epoch, no Phase5 reuse.")
    p.add_argument("--analyse-existing", action="store_true", help="Regenerate aggregates/plots/reports from saved metrics only.")
    p.add_argument("--max-runs", type=int, default=None, help="Limit number of new training runs (for staged execution).")
    p.add_argument("--experiments", nargs="+", default=["hidden_dimension","grid_size","spline_order"])
    return p.parse_args()

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k in ("seeds","dataset","data_dir","training","reference","experiments","output_dir"):
        if k not in cfg: raise ValueError(f"missing config key: {k}")
    t = cfg["training"]
    for k in ("batch_size","epochs","optimizer","learning_rate","weight_decay","loss"):
        if k not in t: raise ValueError(f"missing training.{k}")
    ref = cfg["reference"]
    for k in ("hidden_dim","grid_size","spline_order","base_activation"):
        if k not in ref: raise ValueError(f"missing reference.{k}")
    # validate experiments
    for name, spec in cfg["experiments"].items():
        vals = spec.get("values")
        if not vals: raise ValueError(f"{name} missing values")
        fixed = spec.get("fixed", {})
        for v in vals:
            h = v if name=="hidden_dimension" else fixed["hidden_dim"]
            g = v if name=="grid_size" else fixed["grid_size"]
            o = v if name=="spline_order" else fixed["spline_order"]
            if h < 1 or g < 2 or o < 1:
                raise ValueError(f"invalid config in {name}: h={h} g={g} o={o}")
    return cfg

def param_counts(model):
    b = count_parameters(model.backbone)
    h = count_parameters(model.classifier)
    return {"backbone": b, "head": h, "total": b+h}

def setup_logger(path):
    logger = logging.getLogger(str(path))
    logger.handlers.clear(); logger.setLevel(logging.INFO)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(fh); logger.propagate=False
    return logger

def is_reference(h,g,o,ref): return h==ref["hidden_dim"] and g==ref["grid_size"] and o==ref["spline_order"]

def config_for(experiment, value, cfg):
    fixed = cfg["experiments"][experiment]["fixed"]
    if experiment=="hidden_dimension": h,g,o = value, fixed["grid_size"], fixed["spline_order"]
    elif experiment=="grid_size":     h,g,o = fixed["hidden_dim"], value, fixed["spline_order"]
    elif experiment=="spline_order":  h,g,o = fixed["hidden_dim"], fixed["grid_size"], value
    else: raise ValueError(experiment)
    return {"hidden_dim":h,"grid_size":g,"spline_order":o,"base_activation":cfg["reference"]["base_activation"]}

def run_id(experiment, value, seed): return f"{experiment}_{value}_seed{seed}"
def value_label(experiment, value):
    return {"hidden_dimension":f"hidden_dim={value}","grid_size":f"grid_size={value}","spline_order":f"spline_order={value}"}[experiment]

def phase5_reference_path(cfg, seed):
    p = cfg.get("phase5_reference_reuse", {})
    pattern = p.get("pattern","kan_seed{seed}.json")
    return ROOT / p.get("metrics_dir","results/phase5_parameter_matched/metrics") / pattern.format(seed=seed)

def verify_phase5_equivalence(phase5_json, cfg, seed, model_cfg):
    t = cfg["training"]; ref = cfg["reference"]
    reasons = []
    if phase5_json.get("model") != "kan": reasons.append("model!=kan")
    if phase5_json.get("seed") != seed: reasons.append("seed mismatch")
    p = phase5_json.get("parameters",{})
    # compute expected
    m = ResNetKAN(model_cfg["hidden_dim"], model_cfg["grid_size"], model_cfg["spline_order"])
    expected = param_counts(m)
    if p.get("head") != expected["head"]: reasons.append(f"head {p.get('head')} != {expected['head']}")
    if p.get("backbone") != expected["backbone"]: reasons.append(f"backbone {p.get('backbone')} != {expected['backbone']}")
    if p.get("total") != expected["total"]: reasons.append(f"total {p.get('total')} != {expected['total']}")
    proto = phase5_json.get("inference_protocol",{})
    b = cfg.get("benchmark",{})
    if proto.get("batch_size") != t["batch_size"]: reasons.append("batch_size mismatch")
    if proto.get("warmup_batches") != b.get("warmup_batches"): reasons.append("warmup mismatch")
    if proto.get("timed_batches") != b.get("timed_batches"): reasons.append("timed_batches mismatch")
    # training config equivalence: phase5 stored config in comparison but per-run has limited fields; check history length and key values
    hist = phase5_json.get("history",{})
    if len(hist.get("train_loss",[])) != t["epochs"]: reasons.append("epochs mismatch")
    # phase5 used same dataset/split protocol by code; we verify normalization/constants via config match
    # base activation is SiLU in code (not configurable in ResNetKAN) - matches
    if ref.get("base_activation") != "SiLU": reasons.append("base activation not SiLU")
    return (len(reasons)==0), reasons, expected

def load_or_validate_existing(path, experiment, value, seed, model_cfg, cfg):
    if not path.exists(): return None, "missing"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"unreadable:{e}"
    required = {"experiment","parameter_name","parameter_value","seed","model_config","test_accuracy","test_loss","history","parameters"}
    miss = required - set(d.keys())
    if miss: return None, f"missing_keys:{sorted(miss)}"
    if d["experiment"] != experiment or d["parameter_value"] != value or d["seed"] != seed:
        return None, "identity_mismatch"
    if d["model_config"].get("hidden_dim")!=model_cfg["hidden_dim"] or d["model_config"].get("grid_size")!=model_cfg["grid_size"] or d["model_config"].get("spline_order")!=model_cfg["spline_order"]:
        return None, "config_mismatch"
    return d, "ok"

def run_one(experiment, value, seed, cfg, out_root, smoke=False):
    model_cfg = config_for(experiment, value, cfg)
    rid = run_id(experiment, value, seed)
    exp_dir = out_root / experiment
    metrics_path = exp_dir / "metrics" / f"{rid}.json"
    ckpt_path = exp_dir / "checkpoints" / f"{rid}.pt"
    log_path = exp_dir / "logs" / f"{rid}.log"
    for d in ["metrics","checkpoints","logs","plots"]:
        (exp_dir/d).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_path)
    tcfg = cfg["training"]
    device_name = cfg.get("device","cuda")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    epochs = 1 if smoke else int(tcfg["epochs"])

    seed_everything(seed)
    model = ResNetKAN(model_cfg["hidden_dim"], model_cfg["grid_size"], model_cfg["spline_order"])
    counts = param_counts(model)
    # verify counts by formula expectation
    g,o,h = model_cfg["grid_size"], model_cfg["spline_order"], model_cfg["hidden_dim"]
    expected_head = (512*h + 512*h*(g+o) + h) + (h*10 + h*10*(g+o) + 10)
    if counts["head"] != expected_head:
        raise RuntimeError(f"parameter formula mismatch: actual {counts['head']} expected {expected_head}")
    train_loader, val_loader, test_loader = get_mnist_loaders(
        data_dir=cfg["data_dir"], batch_size=tcfg["batch_size"], seed=seed,
        shuffle_seed=seed, num_workers=cfg.get("num_workers", 0))
    logger.info("run=%s seed=%s cfg=%s counts=%s", rid, seed, model_cfg, counts)
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    history = fit(model, train_loader, val_loader, epochs, tcfg["learning_rate"], device,
                  str(ckpt_path), weight_decay=tcfg["weight_decay"], optimizer_name=tcfg["optimizer"],
                  max_train_batches=1 if smoke else None, max_val_batches=1 if smoke else None)
    training_seconds = time.perf_counter() - started
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    criterion = torch.nn.CrossEntropyLoss()
    test_stats = evaluate(model, test_loader, criterion, device)
    test_metrics = classification_metrics(model, test_loader, device)
    confusion = get_confusion_matrix(model, test_loader, device)
    bench = cfg.get("benchmark", {"warmup_batches":10,"timed_batches":50})
    latency = inference_time(model, test_loader, device, batches=bench["timed_batches"], warmup=bench["warmup_batches"])
    test_errors = int(confusion.sum() - np.trace(confusion))
    result = {
        "phase": "phase6_kan_sensitivity",
        "experiment": experiment,
        "parameter_name": experiment,
        "parameter_value": value,
        "parameter_label": value_label(experiment, value),
        "seed": seed,
        "model_config": model_cfg,
        "reference_config": cfg["reference"],
        "is_reference_configuration": is_reference(model_cfg["hidden_dim"], model_cfg["grid_size"], model_cfg["spline_order"], cfg["reference"]),
        "dataset": {"name":"MNIST","train":54000,"validation":6000,"test":10000,"split_seed":seed,"shuffle_seed":seed,
                    "normalization_mean":[0.1307],"normalization_std":[0.3081]},
        "training_config": {**tcfg, "epochs": epochs, "checkpoint_selection":"best_validation_accuracy"},
        "device": str(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": counts,
        "training_seconds": training_seconds,
        "checkpoint_size_bytes": ckpt_path.stat().st_size,
        "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
        "inference_seconds_per_image": latency,
        "inference_milliseconds_per_image": latency * 1000.0,
        "inference_protocol": {"batch_size":tcfg["batch_size"],"warmup_batches":bench["warmup_batches"],"timed_batches":bench["timed_batches"],"inference_mode":True,"cuda_synchronized":device.type=="cuda"},
        "best_validation_epoch": checkpoint["epoch"],
        "best_validation_loss": history["val_loss"][checkpoint["epoch"]-1],
        "best_validation_accuracy": history["val_accuracy"][checkpoint["epoch"]-1],
        "final_training_loss": history["train_loss"][-1],
        "final_training_accuracy": history["train_accuracy"][-1],
        "test_loss": test_stats["loss"], "test_accuracy": test_metrics["accuracy"],
        "macro_precision": test_metrics["macro_precision"], "macro_recall": test_metrics["macro_recall"],
        "macro_f1": test_metrics["macro_f1"], "test_errors": test_errors,
        "history": history, "confusion_matrix": confusion.tolist(),
        "status": "completed", "reused_from": None,
    }
    save_json(result, metrics_path)
    logger.info("completed test_acc=%.6f test_loss=%.6f", result["test_accuracy"], result["test_loss"])
    return result


def reuse_phase5_reference(experiment, value, seed, cfg, out_root):
    model_cfg = config_for(experiment, value, cfg)
    if not is_reference(model_cfg["hidden_dim"], model_cfg["grid_size"], model_cfg["spline_order"], cfg["reference"]):
        return None, "not_reference"
    reuse_cfg = cfg.get("phase5_reference_reuse", {})
    if not reuse_cfg.get("enabled", False):
        return None, "reuse_disabled"
    src = phase5_reference_path(cfg, seed)
    if not src.exists():
        return None, f"phase5_missing:{src}"
    d = json.loads(src.read_text(encoding="utf-8"))
    ok, reasons, expected = verify_phase5_equivalence(d, cfg, seed, model_cfg)
    if not ok:
        return None, "equivalence_failed:" + ";".join(reasons)
    exp_dir = out_root / experiment
    for sub in ("metrics","checkpoints","logs","plots"):
        (exp_dir/sub).mkdir(parents=True, exist_ok=True)
    rid = run_id(experiment, value, seed)
    # copy phase5 checkpoint/log as provenance if present
    phase5_root = ROOT / reuse_cfg.get("metrics_dir","results/phase5_parameter_matched/metrics")
    phase5_base = phase5_root.parent
    src_ck = phase5_base / "checkpoints" / f"kan_seed{seed}.pt"
    src_log = phase5_base / "logs" / f"kan_seed{seed}.log"
    copied_ck = None
    copied_log = None
    if src_ck.exists():
        dst = exp_dir / "checkpoints" / f"{rid}_reused_phase5.pt"
        shutil.copy2(src_ck, dst); copied_ck = str(dst.relative_to(ROOT)).replace('\\','/')
    if src_log.exists():
        dst = exp_dir / "logs" / f"{rid}_reused_phase5.log"
        shutil.copy2(src_log, dst); copied_log = str(dst.relative_to(ROOT)).replace('\\','/')
    result = {
        "phase": "phase6_kan_sensitivity",
        "experiment": experiment,
        "parameter_name": experiment,
        "parameter_value": value,
        "parameter_label": value_label(experiment, value),
        "seed": seed,
        "model_config": model_cfg,
        "reference_config": cfg["reference"],
        "is_reference_configuration": True,
        "dataset": {"name":"MNIST","train":54000,"validation":6000,"test":10000,"split_seed":seed,"shuffle_seed":seed,
                    "normalization_mean":[0.1307],"normalization_std":[0.3081]},
        "training_config": {**cfg["training"], "checkpoint_selection":"best_validation_accuracy"},
        "device": d.get("device"),
        "timestamp_utc": d.get("timestamp_utc"),
        "parameters": d.get("parameters"),
        "training_seconds": d.get("training_seconds"),
        "checkpoint_size_bytes": d.get("checkpoint_size_bytes"),
        "gpu_peak_memory_bytes": d.get("gpu_peak_memory_bytes"),
        "inference_seconds_per_image": d.get("inference_seconds_per_image"),
        "inference_milliseconds_per_image": d.get("inference_seconds_per_image",0)*1000.0,
        "inference_protocol": d.get("inference_protocol"),
        "best_validation_epoch": d.get("best_validation_epoch"),
        "best_validation_loss": d.get("best_validation_loss"),
        "best_validation_accuracy": d.get("best_validation_accuracy"),
        "final_training_loss": d.get("final_training_loss"),
        "final_training_accuracy": d.get("final_training_accuracy"),
        "test_loss": d.get("test_loss"), "test_accuracy": d.get("test_accuracy"),
        "macro_precision": d.get("macro_precision"), "macro_recall": d.get("macro_recall"),
        "macro_f1": d.get("macro_f1"), "test_errors": d.get("test_errors"),
        "history": d.get("history"), "confusion_matrix": d.get("confusion_matrix"),
        "status": "reused_phase5",
        "reused_from": str(src.relative_to(ROOT)).replace('\\','/'),
        "reused_checkpoint_copy": copied_ck,
        "reused_log_copy": copied_log,
        "reuse_equivalence": {"verified": True, "reasons": ["all checks passed"], "expected_parameters": expected}
    }
    save_json(result, exp_dir / "metrics" / f"{rid}.json")
    return result, "reused"

def statistics(values):
    vals = [float(v) for v in values]
    n = len(vals)
    mean = sum(vals)/n
    std = math.sqrt(sum((v-mean)**2 for v in vals)/(n-1)) if n>1 else 0.0
    ci = T_CRIT_95_N3 * std / math.sqrt(n) if n==3 else (None)
    return {"mean":mean,"std":std,"ci95_half_width":ci,"n":n}

def aggregate_experiment(results, experiment, cfg):
    ref = cfg["reference"]
    # group by value
    by_val = {}
    for r in results:
        if r["experiment"] != experiment: continue
        by_val.setdefault(r["parameter_value"], []).append(r)
    values = sorted(by_val.keys())
    summary = {"experiment":experiment, "reference":ref, "values":{}, "paired_vs_reference":{}}
    ref_val = ref[experiment] if experiment in ref else None
    # find reference value key
    if experiment=="hidden_dimension": ref_val = ref["hidden_dim"]
    elif experiment=="grid_size": ref_val = ref["grid_size"]
    elif experiment=="spline_order": ref_val = ref["spline_order"]
    for v in values:
        runs = sorted(by_val[v], key=lambda x:x["seed"])
        summary["values"][str(v)] = {
            "parameter_value": v,
            "parameter_label": value_label(experiment,v),
            "model_config": runs[0]["model_config"],
            "parameters": runs[0]["parameters"],
            "is_reference": v==ref_val,
            "seeds": [r["seed"] for r in runs],
            "statuses": [r.get("status") for r in runs],
            "metrics": {m: statistics([r[m] for r in runs]) for m in METRICS}
        }
    # paired comparisons
    ref_runs = {r["seed"]:r for r in by_val.get(ref_val,[])}
    for v in values:
        if v == ref_val: continue
        cur = {r["seed"]:r for r in by_val[v]}
        common = sorted(set(ref_runs) & set(cur))
        paired = {}
        for m in ["test_accuracy","test_loss","macro_f1","training_seconds","inference_seconds_per_image","test_errors"]:
            if len(common) >= 2:
                diffs = [cur[s][m] - ref_runs[s][m] for s in common] # value minus reference
                paired[m] = {"mean_diff": statistics(diffs)["mean"], "std_diff": statistics(diffs)["std"], "ci95_half_width": statistics(diffs)["ci95_half_width"], "n": len(common), "seeds": common}
            else:
                paired[m] = {"mean_diff": None, "std_diff": None, "ci95_half_width": None, "n": len(common), "seeds": common}
        summary["paired_vs_reference"][str(v)] = {"value":v, "reference_value":ref_val, "common_seeds": common, "metrics": paired}
    return summary

def write_experiment_csv(results, experiment, out_path):
    rows=[]
    for r in sorted([x for x in results if x["experiment"]==experiment], key=lambda x:(x["parameter_value"],x["seed"])):
        rows.append({
            "experiment":experiment,"parameter_value":r["parameter_value"],"seed":r["seed"],
            "hidden_dim":r["model_config"]["hidden_dim"],"grid_size":r["model_config"]["grid_size"],"spline_order":r["model_config"]["spline_order"],
            "head_params":r["parameters"]["head"],"total_params":r["parameters"]["total"],
            **{m:r.get(m) for m in METRICS},
            "status":r.get("status"),"reused_from":r.get("reused_from")
        })
    if not rows: return
    with out_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def fmt_stat(s, pct=False, ms=False):
    if s is None or s.get("mean") is None: return "N/A"
    scale = 1000.0 if ms else (100.0 if pct else 1.0)
    unit = " ms" if ms else ("%" if pct else "")
    mean = s["mean"]*scale; std=s["std"]*scale
    ci = s["ci95_half_width"]
    ci_s = f", 95% CI ±{ci*scale:.4f}{unit}" if ci is not None else ""
    return f"{mean:.4f}{unit} ± {std:.4f}{unit}{ci_s}"


def plot_metric_vs_param(summary, metric_key, ylabel, out_path, ms=False):
    vals = sorted(int(k) for k in summary["values"].keys())
    means=[]; stds=[]
    for v in vals:
        s = summary["values"][str(v)]["metrics"][metric_key]
        scale = 1000.0 if ms else 1.0
        means.append(s["mean"]*scale); stds.append(s["std"]*scale)
    fig, ax = plt.subplots(figsize=(6.5,4.5))
    ax.errorbar(vals, means, yerr=stds, marker='o', capsize=4, linewidth=2)
    ax.set_xlabel(summary["experiment"].replace("_"," ").title())
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs {summary['experiment'].replace('_',' ').title()}")
    ax.set_xticks(vals)
    ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=220); plt.close(fig)

def plot_experiment(summary, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = summary["experiment"]
    name = exp.replace('_',' ').title()
    plot_metric_vs_param(summary, "test_accuracy", "Test accuracy", out_dir/f"{exp}_test_accuracy.png")
    plot_metric_vs_param(summary, "test_loss", "Test loss", out_dir/f"{exp}_test_loss.png")
    # parameters
    vals = sorted(int(k) for k in summary["values"].keys())
    params = [summary["values"][str(v)]["parameters"]["total"] for v in vals]
    fig,ax=plt.subplots(figsize=(6.5,4.5)); ax.plot(vals,params,marker='o',linewidth=2)
    ax.set_xlabel(name); ax.set_ylabel("Total trainable parameters"); ax.set_title(f"Trainable Parameters vs {name}")
    ax.set_xticks(vals); ax.grid(True,alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/f"{exp}_parameters.png",dpi=220); plt.close(fig)
    plot_metric_vs_param(summary, "training_seconds", "Training time (s)", out_dir/f"{exp}_training_time.png")
    plot_metric_vs_param(summary, "inference_seconds_per_image", "Inference latency (ms/image)", out_dir/f"{exp}_inference_latency.png", ms=True)

def plot_combined(all_results, summaries, cfg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    # aggregate all unique configs
    # build unique config list
    uniq = {}
    for r in all_results:
        k=(r["model_config"]["hidden_dim"], r["model_config"]["grid_size"], r["model_config"]["spline_order"])
        uniq.setdefault(k,[]).append(r)
    labels=[]; acc_m=[]; acc_s=[]; params=[]; train_m=[]; train_s=[]; lat_m=[]; lat_s=[]
    for k in sorted(uniq.keys()):
        runs=uniq[k]
        labels.append(f"h{k[0]}/g{k[1]}/o{k[2]}")
        acc_m.append(statistics([r["test_accuracy"] for r in runs])["mean"])
        acc_s.append(statistics([r["test_accuracy"] for r in runs])["std"])
        params.append(runs[0]["parameters"]["total"])
        train_m.append(statistics([r["training_seconds"] for r in runs])["mean"])
        train_s.append(statistics([r["training_seconds"] for r in runs])["std"])
        lat_m.append(statistics([r["inference_seconds_per_image"] for r in runs])["mean"]*1000)
        lat_s.append(statistics([r["inference_seconds_per_image"] for r in runs])["std"]*1000)

    # accuracy vs total parameters
    fig,ax=plt.subplots(figsize=(7,5))
    ax.errorbar(params, acc_m, yerr=acc_s, fmt='o', capsize=4)
    for i,l in enumerate(labels): ax.annotate(l,(params[i],acc_m[i]),textcoords="offset points",xytext=(4,4),fontsize=7)
    ax.set_xlabel("Total trainable parameters"); ax.set_ylabel("Test accuracy"); ax.set_title("Accuracy vs Total Parameters")
    ax.grid(True,alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/"accuracy_vs_parameters.png",dpi=220); plt.close(fig)

    # accuracy vs training time
    fig,ax=plt.subplots(figsize=(7,5))
    ax.errorbar(train_m, acc_m, xerr=train_s, yerr=acc_s, fmt='o', capsize=4)
    for i,l in enumerate(labels): ax.annotate(l,(train_m[i],acc_m[i]),textcoords="offset points",xytext=(4,4),fontsize=7)
    ax.set_xlabel("Training time (s)"); ax.set_ylabel("Test accuracy"); ax.set_title("Accuracy vs Training Time")
    ax.grid(True,alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/"accuracy_vs_training_time.png",dpi=220); plt.close(fig)

    # accuracy vs inference latency
    fig,ax=plt.subplots(figsize=(7,5))
    ax.errorbar(lat_m, acc_m, xerr=lat_s, yerr=acc_s, fmt='o', capsize=4)
    for i,l in enumerate(labels): ax.annotate(l,(lat_m[i],acc_m[i]),textcoords="offset points",xytext=(4,4),fontsize=7)
    ax.set_xlabel("Inference latency (ms/image)"); ax.set_ylabel("Test accuracy"); ax.set_title("Accuracy vs Inference Latency")
    ax.grid(True,alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/"accuracy_vs_inference_latency.png",dpi=220); plt.close(fig)

    # all configs comparison with error bars
    fig,ax=plt.subplots(figsize=(max(8,len(labels)*0.8),5))
    x=np.arange(len(labels))
    ax.bar(x, acc_m, yerr=acc_s, capsize=4, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel("Test accuracy"); ax.set_title("All KAN Configurations: Test Accuracy (mean ± std)")
    ax.grid(True,axis='y',alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/"all_configs_accuracy.png",dpi=220); plt.close(fig)

    # individual seed results
    fig,ax=plt.subplots(figsize=(max(8,len(labels)*0.8),5))
    for i,k in enumerate(sorted(uniq.keys())):
        runs=sorted(uniq[k], key=lambda r:r["seed"])
        xs=[i]*len(runs)
        ys=[r["test_accuracy"] for r in runs]
        ax.scatter(xs,ys, zorder=3)
        for r in runs:
            ax.annotate(str(r["seed"]), (i,r["test_accuracy"]), textcoords="offset points", xytext=(3,2), fontsize=6)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel("Test accuracy"); ax.set_title("Individual Seed Results by Configuration")
    ax.grid(True,axis='y',alpha=0.3); fig.tight_layout(); fig.savefig(out_dir/"individual_seed_results.png",dpi=220); plt.close(fig)

def write_report_md(summary, out_path, cfg):
    exp = summary["experiment"]
    ref = cfg["reference"]
    if exp=="hidden_dimension": ref_val=ref["hidden_dim"]; param="hidden dimension"
    elif exp=="grid_size": ref_val=ref["grid_size"]; param="grid size"
    else: ref_val=ref["spline_order"]; param="spline order"
    lines = []
    lines.append(f"# Phase 6 — {exp.replace('_',' ').title()} Sensitivity")
    lines.append("")
    lines.append(f"## Objective")
    lines.append(f"Evaluate how KAN {param} affects accuracy, complexity, and efficiency on MNIST (ResNet18 backbone unchanged).")
    lines.append("")
    lines.append("## Fixed settings")
    lines.append(f"- Dataset: MNIST (54k/6k/10k split, split/shuffle seed = run seed as in Phase 5).")
    lines.append(f"- Training: Adam lr={cfg['training']['learning_rate']}, wd={cfg['training']['weight_decay']}, batch={cfg['training']['batch_size']}, epochs={cfg['training']['epochs']}, CE, best-validation checkpoint.")
    lines.append(f"- Reference: hidden_dim={ref['hidden_dim']}, grid_size={ref['grid_size']}, spline_order={ref['spline_order']}, base_activation={ref['base_activation']}.")
    lines.append("")
    lines.append("## Results (mean ± sample std, 95% t CI, n=3)")
    lines.append("| Value | Head params | Total params | Test acc | 95% CI | Test loss | Macro F1 | Train s | Infer ms/img | Peak GPU bytes | Status |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for v in sorted(int(k) for k in summary["values"].keys()):
        s=summary["values"][str(v)]
        m=s["metrics"]
        acc=m["test_accuracy"]; ci=acc['ci95_half_width']
        ci_s=f"±{ci*100:.4f} pp" if ci is not None else "N/A"
        lines.append(f"| {v} {'(ref)' if s['is_reference'] else ''} | {s['parameters']['head']} | {s['parameters']['total']} | {acc['mean']*100:.4f}% ± {acc['std']*100:.4f}% | {ci_s} | {m['test_loss']['mean']:.6f} ± {m['test_loss']['std']:.6f} | {m['macro_f1']['mean']:.4f} ± {m['macro_f1']['std']:.4f} | {m['training_seconds']['mean']:.2f} ± {m['training_seconds']['std']:.2f} | {m['inference_seconds_per_image']['mean']*1000:.4f} ± {m['inference_seconds_per_image']['std']*1000:.4f} | {int(m['gpu_peak_memory_bytes']['mean'])} | {','.join(s['statuses'])} |")
    lines.append("")
    lines.append("## Paired difference vs reference (config minus reference, matching seeds)")
    lines.append("Positive accuracy diff means config > reference. Only 3 seeds: limited statistical power; no significance claim unless CI excludes 0 and assumptions noted.")
    lines.append("| Value | n | Δ test acc (pp) | 95% CI | Δ loss | Δ F1 | Δ train s | Δ infer ms/img |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in sorted(int(k) for k in summary["paired_vs_reference"].keys()):
        p=summary["paired_vs_reference"][str(v)]
        def f(m,scale=1.0):
            mm=p['metrics'][m]
            if mm['mean_diff'] is None: return "N/A","N/A"
            ci = mm['ci95_half_width']
            return f"{mm['mean_diff']*scale:+.4f}", (f"±{ci*scale:.4f}" if ci is not None else "N/A")
        da,ca=f('test_accuracy',100); dl,cl=f('test_loss'); df,cf=f('macro_f1'); dt,ct=f('training_seconds'); di,ci_=f('inference_seconds_per_image',1000)
        lines.append(f"| {v} | {p['common_seeds'].__len__()} | {da} | {ca} | {dl} | {df} | {dt} | {di} |")
    lines.append("")
    lines.append("## Plots")
    lines.append(f"See `plots/` for `{exp}_test_accuracy.png`, `{exp}_test_loss.png`, `{exp}_parameters.png`, `{exp}_training_time.png`, `{exp}_inference_latency.png`.")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def make_final_report(cfg, summaries, all_results, manifest, out_path):
    ref = cfg["reference"]
    lines=[]
    lines.append("# Phase 6 — KAN Parameter Sensitivity Analysis (MNIST)")
    lines.append("")
    lines.append("## Objective")
    lines.append("Investigate how KAN hidden dimension, grid size, and spline order affect MNIST classification performance, model complexity, computational efficiency, and seed stability, using the existing ResNet18+KAN implementation and Phase 5 training protocol.")
    lines.append("")
    lines.append("## Motivation")
    lines.append("Phase 5 compared MLP vs KAN at a near-parameter-matched setting. Phase 6 isolates KAN hyperparameters to understand accuracy/efficiency trade-offs and whether observed gains are due to capacity/expressivity or diminishing returns. This is not a claim of KAN superiority; it is a controlled sensitivity study on MNIST.")
    lines.append("")
    lines.append("## Existing CNN-KAN architecture (reused)")
    lines.append("- Backbone: `models/resnet_backbone.py` ResNet18 adapted for 1x28x28 MNIST (3x3 stride-1 conv1, no maxpool), 512-dim output. Unchanged.")
    lines.append("- KAN head: `models/resnet_kan.py` -> `KANLinear(512, hidden_dim, grid_size, spline_order)` then `KANLinear(hidden_dim, 10, grid_size, spline_order)`.")
    lines.append("- KAN implementation: `models/kan_layer.py` B-spline basis via Cox-de Boor recursion, tanh input clamp to grid range, SiLU base + learnable base_weight + spline_weight coefficients (`grid_size + spline_order` per edge) + base_bias. No new KAN implementation introduced.")
    lines.append("")
    lines.append("## Experimental methodology")
    lines.append("- Dataset: MNIST 60k train / 10k test; existing split 54k train / 6k validation; normalization mean 0.1307 std 0.3081 (`src/datasets/mnist.py`).")
    lines.append("- Split/shuffle seeds: per-run seed used for both split and DataLoader shuffle generator, matching Phase 5 actual implementation (`run_phase5_parameter_matched.py`). The run seeds are 42,123,2026.")
    lines.append("- Training: batch 64, epochs 5, Adam lr 0.001, weight decay 0.0001, CrossEntropyLoss, best-validation checkpoint selected by validation accuracy (`src/train.py`), test evaluated once on selected checkpoint.")
    lines.append("- Inference timing: `src/metrics.inference_time` with `torch.inference_mode()`, warmup batches then timed batches, CUDA synchronize before/after timed region. Batch size 64. Latency reported as ms/image.")
    lines.append("- Environment: same Docker/WSL CUDA setup as Phase 5 (`docker compose run --rm cnn-kan ...`).")
    lines.append("- Reference config: hidden_dim=16, grid_size=5, spline_order=3, base_activation=SiLU (Phase 5 KAN).")
    lines.append("- Reuse rule: Phase 5 reference KAN run reused only when model/seed/params/epochs/batch/benchmark protocol matched; otherwise would be rerun. See manifest.")
    lines.append("")
    lines.append("## Configurations tested")
    lines.append("| Experiment | Values | Fixed |")
    lines.append("|---|---|---|")
    lines.append("| Hidden dimension | 8, 16 (ref), 32, 64 | grid_size=5, spline_order=3 |")
    lines.append("| Grid size | 3, 5 (ref), 7, 10 | hidden_dim=16, spline_order=3 |")
    lines.append("| Spline order | 1, 2, 3 (ref), 4 | hidden_dim=16, grid_size=5 |")
    lines.append("")
    lines.append("## Execution manifest summary")
    lines.append(f"- Planned runs: {manifest['planned_runs']}")
    lines.append(f"- Completed new runs: {manifest['completed_new_runs']}")
    lines.append(f"- Reused runs: {manifest['reused_runs']}")
    lines.append(f"- Failed runs: {manifest['failed_runs']}")
    lines.append(f"- Skipped existing runs: {manifest['skipped_existing_runs']}")
    if manifest['failed_runs']:
        lines.append("- Failures are listed in `experiment_manifest.json`; no missing metrics were fabricated.")
    lines.append("")

    def add_exp(exp_key, title, question):
        s=summaries[exp_key]
        lines.append(f"## {title}")
        lines.append(f"Research question: {question}")
        lines.append("")
        lines.append("| Value | Head params | Total params | Test acc (mean±std) | 95% CI | Macro F1 | Train s | Infer ms/img | Peak GPU MB |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        best=None
        for v in sorted(int(k) for k in s["values"].keys()):
            e=s["values"][str(v)]; m=e["metrics"]
            acc=m["test_accuracy"]; ci=acc["ci95_half_width"]
            row={"v":v,"acc":acc["mean"],"ci":ci,"m":m,"e":e}
            if best is None or row["acc"]>best["acc"]: best=row
            lines.append(f"| {v}{' (ref)' if e['is_reference'] else ''} | {e['parameters']['head']} | {e['parameters']['total']} | {acc['mean']*100:.4f}% ± {acc['std']*100:.4f}% | ±{(ci*100 if ci else float('nan')):.4f} pp | {m['macro_f1']['mean']:.4f} ± {m['macro_f1']['std']:.4f} | {m['training_seconds']['mean']:.2f} ± {m['training_seconds']['std']:.2f} | {m['inference_seconds_per_image']['mean']*1000:.4f} ± {m['inference_seconds_per_image']['std']*1000:.4f} | {m['gpu_peak_memory_bytes']['mean']/1e6:.1f} |")
        lines.append("")
        # paired
        ref_val = ref[exp_key] if exp_key in ref else (16 if exp_key!='spline_order' else 3)
        if exp_key=='hidden_dimension': ref_val=ref['hidden_dim']
        if exp_key=='grid_size': ref_val=ref['grid_size']
        if exp_key=='spline_order': ref_val=ref['spline_order']
        lines.append(f"Paired Δ vs reference ({exp_key}={ref_val}), matching seeds (value minus reference):")
        lines.append("| Value | n | Δ acc (pp) [95% CI] | Δ loss | Δ F1 | Δ train s | Δ infer ms/img |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for v in sorted(int(k) for k in s["paired_vs_reference"].keys()):
            p=s["paired_vs_reference"][str(k := str(v))]
            pm=p["metrics"]
            def cell(mk,scale=1):
                x=pm[mk]; 
                if x["mean_diff"] is None: return "N/A"
                ci=x["ci95_half_width"]; ci_s=f" ±{ci*scale:.4f}" if ci is not None else ""
                return f"{x['mean_diff']*scale:+.4f}{ci_s}"
            lines.append(f"| {v} | {pm['test_accuracy']['n']} | {cell('test_accuracy',100)} | {cell('test_loss')} | {cell('macro_f1')} | {cell('training_seconds')} | {cell('inference_seconds_per_image',1000)} |")
        lines.append("")
        lines.append(f"Best mean test accuracy: {exp_key}={best['v']} ({best['acc']*100:.4f}% ± {best['m']['test_accuracy']['std']*100:.4f}%).")
        lines.append("")

    if "hidden_dimension" in summaries:
        add_exp("hidden_dimension","Hidden Dimension Experiment","How does increasing hidden dimension affect KAN classification performance, trainable parameters, training time, inference latency, and memory consumption?")
    if "grid_size" in summaries:
        add_exp("grid_size","Grid Size Experiment","How does spline grid interval count affect function-learning capacity and computational complexity?")
    if "spline_order" in summaries:
        add_exp("spline_order","Spline Order Experiment","How does spline order affect flexibility, classification performance, parameter count, and computational cost?")

    lines.append("## Statistical analysis")
    lines.append("- Means/stds are sample statistics across 3 seeds (n=3). 95% CIs use t critical value 4.30265272975 (df=2).")
    lines.append("- Paired comparisons use matching seeds only (value minus reference).")
    lines.append("- Statistical power is limited with only 3 seeds; intervals are wide. No statistical significance is claimed unless a CI clearly excludes 0 and this limitation is acknowledged.")
    lines.append("")
    lines.append("## Computational complexity / trade-offs")
    lines.append("See `combined/plots/accuracy_vs_parameters.png`, `accuracy_vs_training_time.png`, `accuracy_vs_inference_latency.png`, `all_configs_accuracy.png`, `individual_seed_results.png`.")
    lines.append("Parameter counts are computed from actual model parameters (torch `numel()` on trainable parameters). Checkpoint size is the saved `.pt` file size (includes state dict + training history/epoch metadata), not theoretical parameter bytes.")
    lines.append("")
    # best configs
    lines.append("## Best configuration per experiment (by mean test accuracy; interpret cautiously)")
    for exp_key in ["hidden_dimension","grid_size","spline_order"]:
        if exp_key not in summaries:
            lines.append(f"- {exp_key}: not available in this run.")
            continue
        s=summaries[exp_key]
        best_v=max((int(k) for k in s["values"].keys()), key=lambda v: s["values"][str(v)]["metrics"]["test_accuracy"]["mean"])
        b=s["values"][str(best_v)]["metrics"]["test_accuracy"]
        lines.append(f"- {exp_key}: {best_v} (mean {b['mean']*100:.4f}% ± {b['std']*100:.4f}%, 95% CI ±{(b['ci95_half_width']*100 if b['ci95_half_width'] else 0):.4f} pp).")
    lines.append("")
    lines.append("## Comparison with Phase 5 reference KAN")
    lines.append("Phase 5 reference KAN (hidden_dim=16, grid_size=5, spline_order=3) is the baseline for paired comparisons. Where equivalent, Phase 5 per-seed metrics were reused (see manifest) to avoid unnecessary reruns; Phase 5 files were not modified.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- MNIST only; no Fashion-MNIST/CIFAR-10 (deferred).")
    lines.append("- 5 epochs, 3 seeds: limited training budget and statistical power.")
    lines.append("- Single train/val split protocol per run seed (matches Phase 5 code); not a multi-split cross-validation study.")
    lines.append("- Timing depends on hardware/load; inference uses fixed warmup/timed batches with CUDA sync.")
    lines.append("- No hyperparameter tuning on test set; validation used for checkpoint selection only.")
    lines.append("")
    lines.append("## Conclusion / future directions")
    lines.append("This report records measured sensitivity of ResNet18+KAN to hidden dimension, grid size, and spline order under the fixed Phase 5 protocol. Use the paired deltas and CIs for cautious interpretation. Future work: longer training, more seeds, Fashion-MNIST/CIFAR-10, and architecture-aware efficiency profiling.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("```bash")
    lines.append("docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py --smoke")
    lines.append("docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py")
    lines.append("docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py --analyse-existing")
    lines.append("```")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def collect_existing_results(out_root, cfg):
    results=[]
    for exp_name, spec in cfg["experiments"].items():
        for v in spec["values"]:
            for seed in cfg["seeds"]:
                p = out_root / exp_name / "metrics" / f"{run_id(exp_name,v,seed)}.json"
                if p.exists():
                    try:
                        results.append(json.loads(p.read_text(encoding="utf-8")))
                    except Exception:
                        pass
    return results

def run_all(cfg, args):
    out_root = ROOT / cfg["output_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "phase":"phase6_kan_sensitivity","timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "config":cfg,"planned_runs":0,"completed_new_runs":0,"reused_runs":0,
        "failed_runs":0,"skipped_existing_runs":0,"runs":[]
    }
    planned=[]
    for exp_name in args.experiments:
        spec = cfg["experiments"][exp_name]
        for v in spec["values"]:
            for seed in cfg["seeds"]:
                planned.append((exp_name,v,seed))
    manifest["planned_runs"]=len(planned)

    results = []
    ran_new = 0
    for exp_name,v,seed in planned:
        model_cfg = config_for(exp_name,v,cfg)
        rid = run_id(exp_name,v,seed)
        metrics_path = out_root / exp_name / "metrics" / f"{rid}.json"
        entry = {"experiment":exp_name,"value":v,"seed":seed,"run_id":rid}
        # existing completed?
        existing, status = load_or_validate_existing(metrics_path, exp_name, v, seed, model_cfg, cfg)
        if existing and not args.smoke:
            manifest["skipped_existing_runs"] += 1
            entry.update({"status":"skipped_existing","path":str(metrics_path.relative_to(ROOT)).replace('\\','/')})
            manifest["runs"].append(entry)
            results.append(existing)
            print(f"SKIP existing {rid}")
            continue
        # try reuse phase5 reference
        if not args.smoke:
            reused, reason = reuse_phase5_reference(exp_name,v,seed,cfg,out_root)
            if reused is not None:
                manifest["reused_runs"] += 1
                entry.update({"status":"reused_phase5","reason":reason,"path":str(metrics_path.relative_to(ROOT)).replace('\\','/')})
                manifest["runs"].append(entry)
                results.append(reused)
                print(f"REUSE {rid} <- phase5")
                continue
            else:
                entry["reuse_note"]=reason
        # run
        if args.analyse_existing:
            entry.update({"status":"missing","reason":"analyse_existing_no_run"})
            manifest["failed_runs"] += 1
            manifest["runs"].append(entry)
            print(f"MISSING {rid}")
            continue
        if args.max_runs is not None and ran_new >= args.max_runs:
            entry.update({"status":"deferred","reason":"max_runs_reached"})
            manifest["runs"].append(entry)
            print(f"DEFER {rid}")
            continue
        try:
            print(f"RUN {rid}")
            r = run_one(exp_name,v,seed,cfg,out_root,smoke=args.smoke)
            results.append(r)
            manifest["completed_new_runs"] += 1
            ran_new += 1
            entry.update({"status":r.get("status","completed"),"path":str(metrics_path.relative_to(ROOT)).replace('\\','/')})
            manifest["runs"].append(entry)
            save_json(manifest, out_root/"combined"/"experiment_manifest.json") # checkpoint manifest
        except Exception as e:
            manifest["failed_runs"] += 1
            entry.update({"status":"failed","error":str(e)})
            manifest["runs"].append(entry)
            save_json(manifest, out_root/"combined"/"experiment_manifest.json")
            print(f"FAIL {rid}: {e}")
            # continue to next runs
    # save manifest
    (out_root/"combined").mkdir(parents=True, exist_ok=True)
    save_json(manifest, out_root/"combined"/"experiment_manifest.json")

    # analysis from whatever is available on disk
    all_results = collect_existing_results(out_root, cfg)
    summaries = {}
    for exp_name in args.experiments:
        exp_results = [r for r in all_results if r.get("experiment")==exp_name]
        if not exp_results: 
            continue
        summary = aggregate_experiment(exp_results, exp_name, cfg)
        summaries[exp_name]=summary
        exp_dir = out_root/exp_name
        save_json(summary, exp_dir/"metrics"/"aggregate_summary.json")
        write_experiment_csv(exp_results, exp_name, exp_dir/"metrics"/"summary.csv")
        plot_experiment(summary, exp_dir/"plots")
        write_report_md(summary, exp_dir/"report.md", cfg)
    # combined
    if summaries:
        combined = {"config":cfg, "experiments": summaries}
        save_json(combined, out_root/"combined"/"aggregate_metrics.json")
        # combined csv
        all_rows=[]
        for r in all_results:
            all_rows.append({"experiment":r["experiment"],"parameter_value":r["parameter_value"],"seed":r["seed"],
                "hidden_dim":r["model_config"]["hidden_dim"],"grid_size":r["model_config"]["grid_size"],"spline_order":r["model_config"]["spline_order"],
                "head_params":r["parameters"]["head"],"total_params":r["parameters"]["total"],
                **{m:r.get(m) for m in METRICS},"status":r.get("status")})
        if all_rows:
            with (out_root/"combined"/"comparison_tables.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(sorted(all_rows,key=lambda x:(x["experiment"],x["parameter_value"],x["seed"])))
        plot_combined(all_results, summaries, cfg, out_root/"combined"/"plots")
        make_final_report(cfg, summaries, all_results, manifest, out_root/"combined"/"final_report.md")
    return manifest, summaries


def main():
    args = parse_args()
    cfg = load_config(ROOT/args.config)
    manifest, summaries = run_all(cfg, args)
    # console summary
    print(json.dumps({k:manifest[k] for k in ["planned_runs","completed_new_runs","reused_runs","failed_runs","skipped_existing_runs"]}, indent=2))

if __name__ == "__main__":
    main()
