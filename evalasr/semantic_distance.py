from functools import lru_cache

from loguru import logger


@lru_cache(maxsize=1)
def _load_model():
    """Load and cache the multilingual-e5-base sentence encoder."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise RuntimeError(
            'sentence-transformers is not installed. '
            'Run: pip install sentence-transformers'
        )
    logger.info('Loading intfloat/multilingual-e5-base — this may take a moment on first run.')
    return SentenceTransformer('intfloat/multilingual-e5-base')


def compute_semdist(ref_utts, hyp_utts):
    """Compute mean SemDist over all aligned utterance pairs.

    Uses SpeechBrain's BaseSemDistStats (embed_function=model.encode) with intfloat/multilingual-e5-base embeddings.
    Returns the summarize() dict (contains at least 'SemDist'), or None if no pairs found.

    Requires: pip install speechbrain sentence-transformers
    """
    try:
        from speechbrain.utils.semdist import BaseSemDistStats
    except ImportError:
        raise RuntimeError(
            'speechbrain is not installed. Run: pip install speechbrain'
        )

    ids, refs, hyps = [], [], []
    for utt_id, ref in ref_utts.items():
        hyp = hyp_utts.get(utt_id)
        if hyp is None:
            continue
        ids.append(str(utt_id))
        refs.append('passage: ' + ' '.join(str(w) for w in ref.words))
        hyps.append('passage: ' + ' '.join(str(w) for w in hyp.words))

    if not ids:
        return None

    model = _load_model()
    stats = BaseSemDistStats(embed_function=lambda texts: model.encode(texts, convert_to_tensor=True, normalize_embeddings=True), scale=1.0)
    stats.append(ids=ids, predict=hyps, target=refs)
    summary = stats.summarize()
    per_utt = {s['key']: s['semdist'] for s in stats.scores}
    return summary, per_utt
