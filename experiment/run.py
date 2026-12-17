"""Run a raw-data evaluation without changing any saved reference."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import ROOT, CFG, prepare
from retrieval import retrieve, score


def load(folder, protocol):
    return [
        pd.read_pickle(folder / f"{protocol}_{role}.pkl") for role in ("train", "test")
    ]


def evaluate_retrieval(folder, cat):
    anchor = pd.read_csv(ROOT / "saved_results/data/case_scores.csv.gz")
    anchor = anchor[anchor.model == "retrieval"]
    for protocol in (*CFG["protocols"], "dynamic"):
        train, test = load(folder, protocol)
        if protocol == "point_fraction":
            users = {u: i + 1 for i, u in enumerate(sorted(cat.user_id.unique()))}
            ids = {
                k: i + 1
                for i, k in enumerate(
                    sorted({(c["user_id"], c["trip_id"]) for c in test})
                )
            }
        for arm in CFG["arms"]:
            predictions = retrieve(train, test, arm, protocol != "point_fraction")
            rows = score(test, predictions, cat)
            if protocol != "point_fraction":
                rows["age"] = [c["age"] for c in test]
            rows.to_csv(folder / f"{protocol}_retrieval_{arm}.csv", index=False)
            if protocol != "dynamic":
                rows["case_id"] = [ids[k] for k in zip(rows.user_id, rows.trip_id)]
                rows["user_id"] = rows.user_id.map(users)
                ref = anchor[(anchor.protocol == protocol) & (anchor.arm == arm)]
                keys = ["user_id", "case_id", "stage"]
                cols = ["hit_r90_all", "within_200m", "within_1000m"]

                def compare(frame):
                    return frame.set_index(keys, verify_integrity=True).sort_index()[
                        cols
                    ]

                pd.testing.assert_frame_equal(
                    compare(rows), compare(ref), check_dtype=False
                )
            print(protocol, arm, len(rows), flush=True)


def fit(folder, cat, protocol, direction, seed, arm, epochs, device, smoke):
    import torch
    from recurrent import Cases, collate, seed_all, make_model, epoch, predict
    from torch.utils.data import DataLoader

    training, test = load(folder, protocol)
    name = f"{protocol}_{direction}_{seed}_{arm}"
    output = folder / ("smoke" if smoke else "fits") / name
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        training, test = training[:128], test[:32]
    seed_all(seed)
    model = make_model(CFG, cat, direction).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    loader = DataLoader(
        Cases(training, arm),
        batch_size=CFG["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
    )
    cu = torch.tensor(cat.class_user_index.to_numpy(), device=device)
    history = []
    for e in range(1, epochs + 1):
        loss, order = epoch(model, loader, opt, cu, device)
        history.append((e, loss, order))
        if e not in {30, 60, epochs} and not (
            folder.name == "discovery" and e % 5 == 0
        ):
            continue
        rng = torch.get_rng_state()
        predictions = predict(model, test, arm, cat, device, CFG["batch_size"])
        torch.set_rng_state(rng)
        rows = score(test, predictions.class_id, cat)
        rows.to_csv(output / f"{e}.csv", index=False)
        if e not in {30, 60, epochs}:
            continue
        torch.save(model.state_dict(), output / f"{e}.pt")
        pd.DataFrame(history, columns=["epoch", "loss", "order"]).to_csv(
            output / "history.csv", index=False
        )
        print(name, e, loss, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["prepare", "retrieval", "smoke", "discovery", "train", "all"]
    )
    parser.add_argument(
        "--root", type=Path, default=ROOT / "private" / "Geolife Trajectories 1.3"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    full = args.action == "all"
    for cohort in ("discovery", "evaluation"):
        if (
            not full
            and args.action != "prepare"
            and (cohort == "discovery") != (args.action == "discovery")
        ):
            continue
        folder = ROOT / "private" / cohort
        if full or args.action == "prepare":
            prepare(args.root, cohort, folder)
            if not full:
                continue
        cat = pd.read_csv(folder / "catalogue.csv", float_precision="round_trip")
        if cohort == "evaluation" and (full or args.action == "retrieval"):
            evaluate_retrieval(folder, cat)
            if not full:
                continue
        import torch

        torch.set_num_threads(2)
        smoke = args.action == "smoke"
        epochs = 1 if smoke else (90 if cohort == "discovery" else 60)
        for protocol in CFG["protocols"]:
            for direction in CFG["directions"]:
                for seed in CFG["seeds"][: 1 if smoke else None]:
                    for arm in CFG["arms"]:
                        fit(
                            folder,
                            cat,
                            protocol,
                            direction,
                            seed,
                            arm,
                            epochs,
                            args.device,
                            smoke,
                        )
        if not smoke:
            from analysis import summarize

            summarize(folder, cohort)


if __name__ == "__main__":
    main()
