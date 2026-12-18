"""Exploratory WC runner; copied from the verified AFR decomposition runner.
The training loop is unchanged. WC is a post-primary exploratory condition.
"""
import os
import time
import torch
import models
import optimizers
import losses
from losses import get_exp_weights
import utils
from utils.common_utils import get_embeddings_args
from utils.common_utils import set_seed
from utils.common_utils import get_embeddings_loader
from utils.supervised_utils import get_classifier_and_feature_extractor
from utils.supervised_utils import take_step
from utils.supervised_utils import get_last_layer_model
from utils.supervised_utils import rebalance_weights
from utils.supervised_utils import normalize_weights
from utils.supervised_utils import EmbeddingManager
from utils.logging import EmbeddingsLogger
from utils.general import print_time_taken
import json
from pathlib import Path

from afr_decomp import weights as dw
from afr_decomp import weights_wc as cw


class IsolatedEmbeddingsLogger(EmbeddingsLogger):
    """Keep official metric and checkpoint logic, but isolate new outputs."""

    def log_results_save_chkp(self, epoch, holdout_logits, model=None):
        original = self.args.base_model_dir
        try:
            self.args.base_model_dir = self.args.output_dir
            return super().log_results_save_chkp(epoch, holdout_logits, model=model)
        finally:
            self.args.base_model_dir = original


def _check_run(args):
    if not args.output_dir:
        raise ValueError("Specify a new output directory")
    output = Path(args.output_dir)
    root = Path("logs/waterbirds/decomp_class").resolve()
    if output.resolve() != root / f"seed{args.seed}_wc":
        raise ValueError("Use decomp_class/seed{seed}_wc as output")
    expected = {0: (6.0, 0.0), 1: (9.0, 0.1), 2: (5.0, 0.0),
                3: (6.5, 0.1), 4: (7.0, 0.0)}
    if expected.get(args.seed) != (args.gamma, args.reg_coeff):
        raise ValueError("WC requires the primary fixed-500 gamma/lambda")
    settings = {"num_epochs": 500, "optimizer": "sgd_optimizer",
                "scheduler": "constant_lr_scheduler", "init_lr": 0.01,
                "momentum": 0.0, "weight_decay": 0.0, "grad_norm": 1.0,
                "model": "imagenet_resnet50_pretrained", "checkpoint": "final_checkpoint.pt",
                "dataset": "SpuriousDataset", "data_transform": "NoAugWaterbirdsCelebATransform",
                "train_prop": -0.2, "tune_on": "train", "finetune_on_val": True,
                "batch_size": 128}
    for k, v in settings.items():
        actual = getattr(args, k)
        comparable = float(actual) if k == "train_prop" else actual
        if comparable != v:
            raise ValueError(
                f"Expected {k}={v!r}, got {actual!r}"
            )
    if Path(args.base_model_dir).resolve() != Path(f"logs/waterbirds/cosine_80_{args.seed}").resolve():
        raise ValueError("Expected the original cosine Stage 1 directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not args.reuse_embeddings or args.save_embeddings:
        raise ValueError("Require read-only reuse of verified embeddings")
    if not args.rebalance_weights or args.loss != "afr":
        raise ValueError("Require official class rebalancing and AFR loss")
    if args.emb_batch_size != -1 or args.num_augs != 1:
        raise ValueError("Require full-batch training and one embedding view")
    if args.condition == "wgs":
        if args.perm_index is None or not 0 <= args.perm_index < 10:
            raise ValueError("WGS requires --perm_index in [0, 9]")
    elif args.perm_index is not None:
        raise ValueError("Only WGS accepts --perm_index")
    cache = Path(args.base_model_dir) / "embeddings.pkl"
    if not cache.is_file():
        raise FileNotFoundError(cache)
    return cache, dw.file_sha256(cache)


def _assert_close(a, b):
    torch.testing.assert_close(a, b, atol=dw.RELATIONAL_ATOL, rtol=0)


def _prepare_weights(args, logits, embeddings, y, groups, cache_hash):
    # Compute the official inline reference independently of the wrapper.
    reference = normalize_weights(rebalance_weights(
        get_exp_weights(logits, y, gamma=args.gamma), y
    ))
    afr = dw.afr_weights(logits, y, args.gamma, rebalance=True)
    if not torch.equal(afr, reference):
        raise RuntimeError("Official inline AFR and wrapper differ")
    cb = dw.official_class_balance_weights(logits, y)
    dw.validate_waterbirds_layout(y, groups)
    dw.validate_class_balance(cb, y)
    if len(y) != 959 or embeddings.shape[0] != len(y):
        raise ValueError("Unexpected D_RW size or sample alignment")
    if afr.dtype != torch.float32 or afr.device != embeddings.device:
        raise RuntimeError("Unexpected official dtype or device")

    a = afr.detach().cpu().double()
    c = cb.detach().cpu().double()
    g = groups.detach().cpu()
    wg = dw.wg_weights(a, g)
    # Match the verified primary experiment before running this exploratory arm.
    primary = Path("logs/waterbirds/decomp_primary") / f"seed{args.seed}_afr"
    pd = json.loads((primary / "weight_diagnostics.json").read_text())
    expected_meta = {
        "seed": args.seed, "gamma": args.gamma, "lambda": args.reg_coeff,
        "cache_sha256": cache_hash,
        "checkpoint_sha256": dw.file_sha256(Path(args.base_model_dir) / args.checkpoint),
        "sample_order_fingerprint": dw.sample_order_fingerprint(y, groups, cache_hash),
        "train_decomp_sha256": dw.file_sha256(Path(__file__).with_name("train_decomp.py")),
        "weights_code_sha256": dw.file_sha256(dw.__file__),
    }
    for key, value in expected_meta.items():
        if pd[key] != value:
            raise RuntimeError(f"Primary mismatch: {key}: {pd[key]!r} != {value!r}")
    pv = torch.load(primary / "weight_vectors.pt", map_location="cpu")
    for key, value in {"afr_weights": afr.detach().cpu(),
                       "cb_weights": cb.detach().cpu(),
                       "targets": y.detach().cpu(), "groups": g}.items():
        if not torch.equal(pv[key], value):
            raise RuntimeError(f"Primary tensor mismatch: {key}")
    if not torch.equal(cw.to_training_dtype(cw.wc_weights(cb, y), like=cb), cb):
        raise RuntimeError("WC applied to gamma-zero CB differs from CB")
    perm = None
    condition = args.condition
    if condition == "afr":
        weights = afr
    elif condition == "cb":
        weights = cb
    else:
        if condition == "wc":
            yc = y.detach().cpu()
            cw.check_groups_nested_in_classes(g, yc)
            custom = cw.wc_weights(a, yc)
            for label in torch.unique(yc):
                mask = yc == label
                z = custom[mask]
                _assert_close(z.sum(), a[mask].sum())
                _assert_close(z.sum(), wg[mask].sum())
                _assert_close(z, z[0].expand_as(z))
        elif condition == "wg":
            custom = wg
        elif condition == "wh":
            custom = dw.wh_weights(a, c, g)
        elif condition == "wgs":
            perm_path = Path(args.perm_dir) / f"seed{args.seed}_k{args.perm_index}.json"
            perm = dw.load_or_create_permutation(
                perm_path, y, groups, cache_hash,
                1000 * args.seed + args.perm_index
            )
            custom = dw.wgs_weights(a, g, perm)
        elif condition == "oracle":
            custom = dw.oracle_weights(g)
        else:
            raise ValueError(condition)

        # Check relational invariants on the float64 decomposition.
        for group in torch.unique(g):
            mask = g == group
            z = custom[mask]
            if condition == "wg":
                _assert_close(z.sum(), a[mask].sum())
                _assert_close(z, z[0].expand_as(z))
            elif condition == "wh":
                _assert_close(z.sum(), c[mask].sum())
                _assert_close(z / z.sum(), a[mask] / a[mask].sum())
            elif condition == "wgs":
                if not torch.equal(z.sort().values, a[mask].sort().values):
                    raise RuntimeError("WGS changed within-group weight values")
                _assert_close(z.sum(), a[mask].sum())
            elif condition == "oracle":
                _assert_close(z.sum(), z.new_tensor(0.25))
        source_total = c.sum() if condition == "wh" else a.sum()
        if condition == "oracle":
            source_total = custom.new_tensor(1.0)
        _assert_close(custom.sum(), source_total)
        weights = dw.to_training_weights(custom, like=afr)

    if weights.dtype != torch.float32 or weights.device != embeddings.device:
        raise RuntimeError("Training weights must match embedding device and dtype")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise RuntimeError("Invalid training weights")
    if abs(weights.double().sum().item() - 1.0) > dw.MASS_ATOL:
        raise RuntimeError("Invalid training weight mass")
    if args.gamma == 0 and condition != "oracle":
        if condition == "wh":
            torch.testing.assert_close(weights, cb, atol=0, rtol=dw.MASS_ATOL)
        elif not torch.equal(weights, cb):
            raise RuntimeError("Gamma-zero weights differ from official CB")

    out = Path(args.output_dir)
    training_cpu = weights.detach().cpu()
    fingerprint = dw.sample_order_fingerprint(y, groups, cache_hash)
    diagnostics = {
        "condition": condition,
        "exploratory": True,
        "primary_code_commit": pd["code_commit"],
        "condition_status": "exploratory_post_hoc",
        "wc_gamma0_equals_cb": True,
        "primary_runner_sha256": expected_meta["train_decomp_sha256"],
        "wc_weights_code_sha256": dw.file_sha256(cw.__file__),
        "tv_wc_cb": dw.total_variation(training_cpu, c),
        "tv_wg_wc": dw.total_variation(wg, training_cpu),
        "seed": args.seed,
        "gamma": args.gamma,
        "lambda": args.reg_coeff,
        "perm_index": args.perm_index,
        "perm_seed": 1000 * args.seed + args.perm_index if perm is not None else None,
        "cache_sha256": cache_hash,
        "sample_order_fingerprint": fingerprint,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "code_commit": args.code_commit,
        "train_decomp_sha256": dw.file_sha256(__file__),
        "weights_code_sha256": dw.file_sha256(dw.__file__),
        "checkpoint_sha256": dw.file_sha256(Path(args.base_model_dir) / args.checkpoint),
        "inline_afr_weight_equal": True,
        "n": len(y),
        "group_counts": {int(k): int((g == k).sum()) for k in torch.unique(g)},
        "group_mass": dw.group_mass(training_cpu, g),
        "class_mass": dw.class_mass(training_cpu, y),
        "global_ess": dw.ess(training_cpu),
        "group_ess": {int(k): dw.ess(training_cpu[g == k]) for k in torch.unique(g)},
        "group_ess_ratio": dw.group_ess_ratio(training_cpu, g),
        "afr_group_ess_ratio": dw.group_ess_ratio(a, g),
        "tv_afr_wg": dw.total_variation(a, wg),
        "tv_wg_cb": dw.total_variation(wg, c),
        "tv_afr_wgs": dw.total_variation(a, training_cpu) if condition == "wgs" else None,
    }
    with (out / "weight_diagnostics.json").open("x") as handle:
        json.dump(diagnostics, handle, indent=2, allow_nan=False)
    torch.save({
        "training_weights": training_cpu,
        "afr_weights": afr.detach().cpu(),
        "official_inline_reference": reference.detach().cpu(),
        "cb_weights": cb.detach().cpu(),
        "targets": y.detach().cpu(),
        "groups": g,
        "permutation": perm,
    }, out / "weight_vectors.pt")
    return weights


def train_embeddings(args):
    assert args.emb_batch_size == -1, f'AFR assumes full batch size (args.emb_batch_size = -1), but got {args.emb_batch_size}'
    tic = time.time()
    cache_path, cache_hash = _check_run(args)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    set_seed(args.seed)
    Log = IsolatedEmbeddingsLogger(args)
    train_loader, holdout_loaders = utils.get_data(args, finetune_on_val=args.finetune_on_val)
    Log.log_data_stats(train_loader, holdout_loaders['test'], holdout_loaders['val'])
    resume_ckpt = os.path.join(args.base_model_dir, args.checkpoint)
    model = getattr(models, args.model)(holdout_loaders["val"].dataset.n_classes).to(device)
    aux = torch.load(resume_ckpt, map_location=device)
    if isinstance(aux, dict):
        model.load_state_dict(aux)
    else:
        model = aux
    model.eval()
    Log.logger.info(f'Model has {utils.count_parameters(model) / 1e6:.2g}M parameters')
    classifier, feature_extractor = get_classifier_and_feature_extractor(model)
    Embedder = EmbeddingManager(device, args)
    loaders = (train_loader, holdout_loaders)
    all_out = Embedder.get_train_test_embeddings(classifier, feature_extractor, loaders)
    if dw.file_sha256(cache_path) != cache_hash:
        raise RuntimeError("Embedding cache changed while loading")
    out, out_test, out_val = all_out
    test_embeddings, _, test_groups, test_y = out_test
    val_embeddings, _, val_groups, val_y = out_val
    embeddings, _, groups, y = out
    logits = classifier(embeddings).detach()
    weights = _prepare_weights(args, logits, embeddings, y, groups, cache_hash)
    loader = get_embeddings_loader(args.emb_batch_size, embeddings, y, weights)
    init_weights = (classifier.weight.detach().clone(), classifier.bias.detach().clone())
    Log.log_group_weights(weights, groups, epoch=0)
    logits_test = classifier(test_embeddings)
    _ = Log.generate_acc_groups(logits_test, test_y, test_groups, epoch=0, partition="test")
    Log.save_holdout_data(test_data=(test_embeddings, test_y, test_groups),
                          val_data=(val_embeddings, val_y, val_groups))
    last_layer = get_last_layer_model(init_weights).to(device)
    last_layer.train()
    optimizer = getattr(optimizers, args.optimizer)(last_layer, args)
    scheduler = getattr(optimizers, args.scheduler)(optimizer, args)
    criterion = getattr(losses, args.loss)()
    for epoch in range(args.num_epochs):
        all_logits = []
        for ds in loader:
            loss, logits = take_step(last_layer, ds, optimizer, criterion, scheduler, init_weights,
                                     args.reg_coeff, max_norm=args.grad_norm)
            all_logits.append(logits)
        logits = torch.concat(all_logits, dim=0)
        if epoch > -1:
            Log.logger.info(f"\nE: {epoch} | L: {loss:1.5e} ")
            _ = Log.generate_acc_groups(logits, y, groups, epoch + 1, "train")
            holdout_logits = (last_layer(test_embeddings), last_layer(val_embeddings))
            Log.log_results_save_chkp(epoch + 1, holdout_logits, model=last_layer)
    Log.finalize_logging(last_layer)
    Log.save_plot(args.output_dir)
    toc = time.time()
    with (Path(args.output_dir) / "runtime.json").open("x") as handle:
        json.dump({"seconds": toc - tic}, handle)
    print_time_taken(toc - tic)
if __name__ == '__main__':
    parser = get_embeddings_args()
    parser.add_argument("--condition", required=True,
                        choices=["wc"])
    parser.add_argument("--perm_index", type=int, default=None)
    parser.add_argument("--perm_dir", default="logs/waterbirds/decomp_permutations")
    parser.add_argument("--code_commit", required=True)
    args = parser.parse_args()
    train_embeddings(args)
