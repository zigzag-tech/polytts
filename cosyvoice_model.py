"""CosyVoice initialization for the single-model sidecar."""

import os


def load_model(factory, model_dir):
    """Run under the sidecar's load lock, optionally using local WeText rules."""
    directory = os.environ.get("COSYVOICE_WETEXT_DIR")
    if not directory:
        return factory(model_dir=model_dir)

    from wetext import wetext

    # Normalizer calls its own imported snapshot_download even with a warm
    # ModelScope cache. Scope the override to WeText during model construction.
    def local_snapshot(repo_id):
        if repo_id != "pengzhendong/wetext":
            raise ValueError(f"Unexpected WeText snapshot: {repo_id}")
        return directory

    original = wetext.snapshot_download
    wetext.snapshot_download = local_snapshot
    try:
        model = factory(model_dir=model_dir)
    finally:
        wetext.snapshot_download = original

    # CosyVoice catches Normalizer errors and otherwise speaks raw input.
    if not model.frontend.text_frontend:
        raise RuntimeError(f"Could not load WeText rules from {directory}")
    return model
