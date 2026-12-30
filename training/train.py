"""Fit the archived conditional risk predictor on a verified feature bank."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter

# Deterministic CUDA matrix products need a cuBLAS workspace setting.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from predictor import ARMS29, GATES, RadioWM, gradient_values, physical_loss, risk_loss


ROWS_DIGEST = "1daa860aa10f4c76901a0d9b1b39ea35c4d56eb96ca94810599de56cd126cd7c"
ARCHIVED_PLAN = "61d52bee03d47ea9304d6e38f535203a8aeddff2b986210fcc88ea7cd328ac10"
FIELDS = 160
EPOCHS29=18

GROUPS=500
seeds=[17,29,43,71,97]

def init(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)

def nowstr():return datetime.now(timezone.utc).isoformat()

def sha_modules(net):
    u=hashlib.sha256()
    for v in net.parameters():u.update(v.detach().cpu().numpy().tobytes())
    return u.hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensors(root, device):
    manifest = root / "locks" / "ROWS.sha256"
    if digest(manifest) != ROWS_DIGEST:
        raise ValueError("Expected the archived ROWS.sha256 for the 160 training fields")
    entries = manifest.read_text(encoding="ascii").splitlines()
    if len(entries) != FIELDS:
        raise ValueError("Incomplete training manifest")
    d = []
    for index, line in enumerate(entries):
        expected, relative = line.split("  ", 1)
        if relative != f"data/features/relay29v1_train{index:03d}.npz":
            raise ValueError(f"Unexpected training record at row {index}")
        path = root / relative
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch in {relative}")
        with np.load(path, allow_pickle=False) as arrays:
            d.append({k: arrays[k] for k in ("x", "y", "m", "truth", "record")})
    for r in d:
        z=r['record'].reshape(5,8,5,6)
        assert np.array_equal(z[:,1:7:2,:,5],z[:,2:7:2,:,5])
        a=r['x'].reshape(5,8,5,16,-1);assert np.array_equal(a[:,1:7:2,:,:,144],a[:,2:7:2,:,:,144])
        assert (a[:,[0,7],:,:,143]==0).all() and (a[:,1:7,:,:,143]==1).all()
    return [torch.from_numpy(np.concatenate([q[k] for q in d])).to(device) for k in ('x','y','m','truth')]



def one(x, y, m, t, arm, sd, output):
    init(sd)
    start = perf_counter()
    pt = output / f"{arm}_{sd}.pt"
    log = pt.with_suffix(".json")
    model=RadioWM(arm).to(x.device);head_sha=sha_modules(model.head);init_hash=sha_modules(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002,foreach=False)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS29,eta_min=.0002)
    gen=torch.Generator(device=x.device).manual_seed(99001+sd)
    epochs=EPOCHS29
    recurrence=[]
    for epoch in range(epochs):
        acc=[];tr=torch.randperm(len(x),device=x.device,generator=gen)
        for ix in tr.split(GROUPS):
            a=x[ix].flatten(0,1);b=y[ix].flatten(0,1)
            sel=torch.randint(len(t),[1024],device=x.device,generator=gen)
            if not acc and epoch==0:
                grad=gradient_values(model,a,b,m[sel],t[sel])
                if arm in GATES:
                    z0,_=risk_loss(model,a,b)
                    zz=torch.autograd.grad(z0,model.gate[-1].bias,allow_unused=True)[0]
                    grad6=0. if zz is None else float(zz[:6].abs().sum())
                    if arm in ['joint','noAge']:assert grad6>0
                    if arm=='cut':assert grad6==0
                else:grad6=0.
            score,info=risk_loss(model,a,b)
            if arm in GATES:
                phys=physical_loss(model,torch.cat([a[::5],m[sel]]),torch.cat([b[::5,2:8],t[sel]]))
            else:phys=torch.zeros_like(score)
            loss=score+phys
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            acc.append(torch.cat([info,torch.stack([phys.detach(),norm.detach()])]))
        schedule.step()
        result=torch.stack(acc).mean(0)
        assert torch.isfinite(result).all().item(),(arm,sd,epoch)
        recurrence.append(result.cpu().tolist())
    sh=sha_modules(model);assert sh!=init_hash
    print(nowstr(),arm,sd,'Brier train',round(recurrence[-1][0],6),'grad',grad,'six',grad6,'s',round(perf_counter()-start,1),flush=True)

    with pt.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    details = dict(
        arm=arm, seed=sd, epochs=epochs, rows_sha=ROWS_DIGEST,
        device=x.device.type, torch_version=str(torch.__version__),
        archived_fitplan_sha256=ARCHIVED_PLAN, start_head=head_sha, start=init_hash,
        end=sh, sha256=digest(pt), grad_forecast_physical=grad, grad_six=grad6,
        seconds=perf_counter()-start, time=nowstr(), train_history=recurrence,
        n_train_fields=FIELDS, positions=len(x)*16,
        parameters=sum(v.numel() for v in model.parameters()),
    )
    with log.open("x", encoding="utf-8") as stream:
        json.dump(details, stream, indent=2, allow_nan=False)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Folder containing data/ and locks/")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="The original fit used CUDA. CPU random draws differ.")
    parser.add_argument("--report-only", action="store_true",
                        help="Fit just the two configurations evaluated in the paper")
    parser.add_argument("--seed", type=int, choices=seeds,
                        help="Fit only this seed (default: use all five)")
    args = parser.parse_args()
    variants = ("joint", "gp") if args.report_only else ARMS29
    selected_seeds = seeds if args.seed is None else [args.seed]
    if not __debug__:
        parser.error("Use standard Python so that the original consistency checks remain enabled.")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output directory. Existing runs are never overwritten.")
    if args.device == "cuda" and (torch.cuda.device_count() != 1 or torch.cuda.mem_get_info(0)[0] <= 4000 * 2**20):
        parser.error("The archived fit expects one visible CUDA GPU with more than 4000 MiB free.")
    init(17)
    data = tensors(args.archive, args.device)
    args.output.mkdir(exist_ok=False, parents=True)
    for sd in selected_seeds:
        records = {arm: one(*data, arm, sd, args.output) for arm in variants}
        assert len({r["start_head"] for r in records.values()}) == 1
        assert len({records[a]["start"] for a in GATES.intersection(variants)}) == 1
        assert all(r["end"] != r["start"] for r in records.values())
    files = sorted(args.output.iterdir())
    assert len(files) == 2 * len(variants) * len(selected_seeds)
    with (args.output / "SHA256SUMS").open("x", encoding="ascii") as stream:
        for path in files:
            stream.write(f"{digest(path)}  {path.name}\n")


if __name__ == "__main__":
    main()
