"""
Regression tests for evalasr.

Known-good WER/SER values are taken from detailed_report.txt and verified
CLI runs against the fixtures in this directory.
"""
import os
import tempfile

import pytest

TESTS_DIR = os.path.dirname(__file__)
REF_ARK = os.path.join(TESTS_DIR, 'ref.txt')
HYP_ARK = os.path.join(TESTS_DIR, 'hyp.txt')
REF_TEXT = os.path.join(TESTS_DIR, 'reftext.txt')
HYP_TEXT = os.path.join(TESTS_DIR, 'hyptext.txt')


# ---------------------------------------------------------------------------
# io.py
# ---------------------------------------------------------------------------

class TestReadRefFile:
    def test_isark_utterance_ids(self):
        from evalasr.io import read_ref_file
        utts = read_ref_file(REF_ARK, isark=True)
        assert set(utts.keys()) == {'1', '2', '3', '4'}

    def test_isark_word_counts(self):
        from evalasr.io import read_ref_file
        utts = read_ref_file(REF_ARK, isark=True)
        assert len(utts['1']) == 3   # "short one here"
        assert len(utts['2']) == 6   # "quite a bit of longer sentence"
        assert len(utts['4']) == 6   # "test sentence okay words ending now"

    def test_no_ark_uses_line_index(self):
        from evalasr.io import read_ref_file
        utts = read_ref_file(REF_ARK, isark=False)
        # Without isark the first token ("1") is treated as a word, not an id
        assert '0' in utts  # keys are string line indices
        assert '3' in utts

    def test_isark_duplicate_utt_raises(self):
        from evalasr.io import read_ref_file
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('utt1 hello world\n')
            f.write('utt1 duplicate\n')
            fname = f.name
        try:
            with pytest.raises(AssertionError):
                read_ref_file(fname, isark=True)
        finally:
            os.unlink(fname)


class TestReadHypFile:
    def test_isark_keys_match_ref(self):
        from evalasr.io import read_hyp_file
        utts = read_hyp_file(HYP_ARK, isark=True, oracle_wer=False)
        assert set(utts.keys()) == {'1', '2', '3', '4'}

    def test_oracle_wer_returns_list(self):
        from evalasr.io import read_hyp_file
        utts = read_hyp_file(HYP_ARK, isark=True, oracle_wer=True)
        for v in utts.values():
            assert isinstance(v, list)


class TestReadKeywordFile:
    def test_returns_set_of_words(self):
        from evalasr.io import read_keyword_file
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('hello\nworld\n')
            fname = f.name
        try:
            kw = read_keyword_file(fname)
            assert kw == {'hello', 'world'}
        finally:
            os.unlink(fname)

    def test_empty_path_returns_empty_set(self):
        from evalasr.io import read_keyword_file
        assert read_keyword_file('') == set()

    def test_multi_word_line_raises(self):
        from evalasr.io import read_keyword_file
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('two words\n')
            fname = f.name
        try:
            with pytest.raises(AssertionError):
                read_keyword_file(fname)
        finally:
            os.unlink(fname)


class TestReadUttGroupMap:
    def test_maps_uttids_to_groups(self):
        from evalasr.io import read_utt_group_map
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('utt1 groupA\nutt2 groupB\n')
            fname = f.name
        try:
            gmap = read_utt_group_map(fname)
            assert gmap == {'utt1': 'groupA', 'utt2': 'groupB'}
        finally:
            os.unlink(fname)

    def test_empty_path_returns_empty_dict(self):
        from evalasr.io import read_utt_group_map
        assert read_utt_group_map('') == {}


class TestLoadOovSet:
    def test_loads_first_token_per_line(self):
        from evalasr.io import load_oov_set
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('someword\nanother\n')
            fname = f.name
        try:
            oov = load_oov_set(fname, use_chardiff=True)
            assert oov == {'someword', 'another'}
        finally:
            os.unlink(fname)

    def test_empty_path_returns_empty_set(self):
        from evalasr.io import load_oov_set
        assert load_oov_set('', use_chardiff=True) == set()


# ---------------------------------------------------------------------------
# process.py — WER / SER / CER
# ---------------------------------------------------------------------------

def _score(ref_f, hyp_f, isark=True, cer=True, use_chardiff=False):
    """Helper: read files and return (summary, error_stats)."""
    oov_words = {'short', 'word', 'okay'}
    keywords_list = {'sentence', 'longer'}
    from evalasr.io import read_ref_file, read_hyp_file
    from evalasr.models import EvalConfig
    from evalasr.process import _score_outputs, _build_output_summary
    ref_utts = read_ref_file(ref_f, isark=isark)
    hyp_utts = read_hyp_file(hyp_f, isark=isark, oracle_wer=False)
    config = EvalConfig(cer=cer, use_chardiff=use_chardiff, keywords=keywords_list, oov_set=oov_words)
    _, error_stats, group_stats = _score_outputs(ref_utts, hyp_utts, config)
    summary = _build_output_summary(error_stats, group_stats, cer=cer, keywords=keywords_list, oov_set=oov_words)
    return summary, error_stats


class TestWerSmallDataset:
    """Ground truth matches CLI default (use_chardiff=False)."""

    def test_total_ref_words(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['total_ref_words'] == 19

    def test_wer(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert round(summary['wer'], 1) == 73.7

    def test_ser_all_wrong(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['ser'] == 100.0

    def test_insertion_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['ins_count'] == 3

    def test_deletion_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['del_count'] == 2

    def test_substitution_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['sub_count'] == 9

    def test_utterance_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK)
        assert summary['total_utterances'] == 4


class TestWerCharDiff:
    """use_chardiff=True uses character-level alignment — matches report_chardiff.txt."""

    def test_wer(self):
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(summary['wer'], 1) == 78.9

    def test_insertion_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert summary['ins_count'] == 5

    def test_deletion_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert summary['del_count'] == 4

    def test_substitution_count(self):
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert summary['sub_count'] == 6

    def test_wip(self):
        _, stats = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(stats.wip, 4) == 21.3158

    def test_wil(self):
        _, stats = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(stats.wil, 4) == 78.6842

    def test_mer(self):
        _, stats = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(stats.mer, 4) == 62.5

    def test_oov_cer(self):
        # oov_set={'short','word','okay'} is passed by the _score helper
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(summary['oov_cer'], 1) == 69.2

    def test_keyword_recall(self):
        # keywords={'sentence','longer'}: 2 predicted out of 4 in reference
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert summary['keyword_recall'] == 0.5

    def test_keyword_precision(self):
        # keywords={'sentence','longer'}: 2 predicted out of 2 in hypothesis
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert summary['keyword_precision'] == 1.0

    def test_keyword_f1(self):
        # F1 = 2 * 0.5 * 1.0 / (0.5 + 1.0)
        summary, _ = _score(REF_ARK, HYP_ARK, use_chardiff=True)
        assert round(summary['keyword_f1'], 6) == round(2/3, 6)


class TestMer:
    def test_mer_default_alignment(self):
        _, stats = _score(REF_ARK, HYP_ARK)
        # 14 errors / (14 + 8 correct) = 14/22
        assert round(stats.mer, 4) == round(14 / 22 * 100, 4)

    def test_mer_zero_for_identical(self):
        _, stats = _score(REF_ARK, REF_ARK)
        assert stats.mer == 0.0


class TestWerZeroErrors:
    def test_identical_ref_hyp_gives_zero_wer(self):
        summary, _ = _score(REF_ARK, REF_ARK)
        assert summary['wer'] == 0.0
        assert summary['ser'] == 0.0
        assert summary['ins_count'] == 0
        assert summary['del_count'] == 0
        assert summary['sub_count'] == 0


class TestCer:
    def test_cer_present_when_enabled(self):
        summary, _ = _score(REF_ARK, HYP_ARK, cer=True)
        assert 'cer' in summary
        assert 0.0 < summary['cer'] < 100.0

    def test_cer_absent_when_disabled(self):
        summary, _ = _score(REF_ARK, HYP_ARK, cer=False)
        assert 'cer' not in summary

    def test_cer_zero_for_identical(self):
        summary, _ = _score(REF_ARK, REF_ARK, cer=True)
        assert summary['cer'] == 0.0


class TestWerTextFormat:
    """Verify the non-ark (plain text) path also produces sensible results."""

    def test_wer_is_numeric(self):
        summary, _ = _score(REF_TEXT, HYP_TEXT, isark=False)
        assert isinstance(summary['wer'], float)
        assert 0.0 <= summary['wer'] <= 100.0


# ---------------------------------------------------------------------------
# Evaluator — new public API
# ---------------------------------------------------------------------------

class TestEvaluatorEvaluate:
    """Evaluator.evaluate() — plain string lists in, EvaluationResult out."""

    def test_returns_evaluation_result(self):
        from evalasr import Evaluator, EvaluationResult
        ev = Evaluator()
        result = ev.evaluate(['hello world'], ['hello world'])
        assert isinstance(result, EvaluationResult)

    def test_zero_wer_identical(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate(['hello world', 'yes no'], ['hello world', 'yes no'])
        assert result.wer == 0.0
        assert result.ser == 0.0

    def test_wer_one_substitution(self):
        from evalasr import Evaluator
        ev = Evaluator()
        # 1 sub / 2 ref words = 50%
        result = ev.evaluate(['hello world'], ['helo world'])
        assert round(result.wer, 1) == 50.0

    def test_wer_one_deletion(self):
        from evalasr import Evaluator
        ev = Evaluator()
        # 1 del / 2 ref words = 50%
        result = ev.evaluate(['hello world'], ['hello'])
        assert round(result.wer, 1) == 50.0

    def test_wer_one_insertion(self):
        from evalasr import Evaluator
        ev = Evaluator()
        # 1 ins / 2 ref words = 50%
        result = ev.evaluate(['hello world'], ['hello extra world'])
        assert round(result.wer, 1) == 50.0

    def test_utt_ids_appear_in_per_utt(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate(['hello'], ['hello'], utt_ids=['utt_001'])
        assert result.per_utt[0]['utt_id'] == 'utt_001'

    def test_per_utt_length_matches_input(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate(['a b', 'c d', 'e f'], ['a b', 'c x', 'e f'])
        assert len(result.per_utt) == 3

    def test_label_is_none_by_default(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate(['hello'], ['hello'])
        assert result.label is None

    def test_cer_disabled_returns_none(self):
        from evalasr import Evaluator
        ev = Evaluator(cer=False)
        result = ev.evaluate(['hello world'], ['helo world'])
        assert result.cer is None

    def test_cer_enabled_returns_float(self):
        from evalasr import Evaluator
        ev = Evaluator(cer=True)
        result = ev.evaluate(['hello world'], ['helo world'])
        assert isinstance(result.cer, float)
        assert result.cer > 0.0

    def test_entity_metrics_absent_without_entity_list(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate(['Google is big'], ['Google is great'])
        assert result.entity_wer is None
        assert result.entity_recall is None
        assert result.entity_precision is None
        assert result.entity_f1 is None

    def test_entity_metrics_present_with_entity_list(self):
        from evalasr import Evaluator
        ev = Evaluator(entity_list=[['google']])
        result = ev.evaluate(['google is big'], ['google is great'])
        assert isinstance(result.entity_wer, float)
        assert isinstance(result.entity_recall, float)

    def test_semdist_none_without_flag(self):
        from evalasr import Evaluator
        ev = Evaluator(semantic_distance=False)
        result = ev.evaluate(['hello world'], ['hello world'])
        assert result.semdist is None


class TestEvaluatorEvaluateFiles:
    """Evaluator.evaluate_files() — ground truth from known fixtures."""

    def test_wer_matches_known_value(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        assert round(result.wer, 1) == 73.7

    def test_ser_all_wrong(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        assert result.ser == 100.0

    def test_total_utterances(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        assert len(result.per_utt) == 4

    def test_error_counts_match_known_values(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        es = result.error_stats
        assert es.ins_count == 3
        assert es.del_count == 2
        assert es.sub_count == 9

    def test_plain_text_format(self):
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_TEXT, HYP_TEXT, isark=False)
        assert isinstance(result.wer, float)
        assert 0.0 <= result.wer <= 100.0


class TestEvaluatorEvaluateMultiple:
    """Evaluator.evaluate_multiple() — N hypothesis sets against one reference."""

    def test_returns_list_of_correct_length(self):
        from evalasr import Evaluator
        ev = Evaluator()
        refs = ['hello world', 'yes no']
        results = ev.evaluate_multiple(refs, [
            ('model_a', ['hello world', 'yes no']),
            ('model_b', ['helo world', 'yes no']),
            ('model_c', ['hello world', 'nope nope']),
        ])
        assert len(results) == 3

    def test_labels_are_set(self):
        from evalasr import Evaluator
        ev = Evaluator()
        refs = ['hello world']
        results = ev.evaluate_multiple(refs, [('a', ['hello world']), ('b', ['helo world'])])
        assert results[0].label == 'a'
        assert results[1].label == 'b'

    def test_wers_are_independent(self):
        from evalasr import Evaluator
        ev = Evaluator()
        refs = ['hello world']
        results = ev.evaluate_multiple(refs, [
            ('perfect', ['hello world']),
            ('wrong', ['helo world']),
        ])
        assert results[0].wer == 0.0
        assert results[1].wer > 0.0

    def test_evaluate_files_multiple_length(self):
        from evalasr import Evaluator
        ev = Evaluator()
        results = ev.evaluate_files_multiple(
            REF_ARK, [HYP_ARK, HYP_ARK], isark=True
        )
        assert len(results) == 2
        assert results[0].label == HYP_ARK
        assert results[1].label == HYP_ARK


# ---------------------------------------------------------------------------
# EvaluationResult — properties and serialisation
# ---------------------------------------------------------------------------

class TestEvaluationResultProperties:
    """Core metric properties on EvaluationResult."""

    def _result(self, refs, hyps, **kwargs):
        from evalasr import Evaluator
        return Evaluator(**kwargs).evaluate(refs, hyps)

    def test_wer_type(self):
        result = self._result(['hello world'], ['helo world'])
        assert isinstance(result.wer, float)

    def test_mer_between_0_and_100(self):
        result = self._result(['hello world'], ['helo world'])
        assert 0.0 <= result.mer <= 100.0

    def test_ser_is_100_when_all_wrong(self):
        result = self._result(['hello world'], ['helo world'])
        assert result.ser == 100.0

    def test_wip_and_wil_sum_to_100(self):
        result = self._result(['hello world'], ['helo world'])
        assert abs(result.wip + result.wil - 100.0) < 1e-9

    def test_per_utt_has_expected_keys(self):
        result = self._result(['hello world'], ['helo world'])
        row = result.per_utt[0]
        for key in ('utt_id', 'ref', 'hyp', 'ins', 'dels', 'subs', 'correct'):
            assert key in row


class TestEvaluationResultToDict:
    """EvaluationResult.to_dict() structure and optional keys."""

    def _result(self, refs, hyps, **kwargs):
        from evalasr import Evaluator
        return Evaluator(**kwargs).evaluate(refs, hyps)

    def test_base_keys_always_present(self):
        d = self._result(['hello world'], ['helo world']).to_dict()
        for key in ('wer', 'mer', 'ser', 'wip', 'wil', 'total_ref_words',
                    'total_utterances', 'insertions', 'deletions', 'substitutions'):
            assert key in d, f'missing key: {key}'

    def test_cer_absent_when_disabled(self):
        d = self._result(['hello world'], ['helo world'], cer=False).to_dict()
        assert 'cer' not in d

    def test_cer_present_when_enabled(self):
        d = self._result(['hello world'], ['helo world'], cer=True).to_dict()
        assert 'cer' in d

    def test_entity_keys_absent_without_entity_list(self):
        d = self._result(['hello world'], ['helo world']).to_dict()
        assert 'entity_wer' not in d

    def test_entity_keys_present_with_entity_list(self):
        d = self._result(['google is big'], ['google is great'],
                         entity_list=[['google']]).to_dict()
        for key in ('entity_wer', 'entity_recall', 'entity_precision', 'entity_f1'):
            assert key in d

    def test_values_are_rounded(self):
        d = self._result(['hello world'], ['helo world']).to_dict()
        # Values should have at most 4 decimal places
        for key in ('wer', 'mer', 'ser', 'wip', 'wil'):
            assert d[key] == round(d[key], 4)


class TestEvaluationResultSave:
    """EvaluationResult.save() writes the expected set of output files."""

    def test_base_files_created(self):
        import tempfile
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        with tempfile.TemporaryDirectory() as outdir:
            result.save(outdir)
            files = set(os.listdir(outdir))
        assert {'alignments.txt', 'metrics.txt', 'errors.txt',
                'evaluation_per_utt.csv', 'evaluation_summary.csv'}.issubset(files)

    def test_entities_file_created_with_entity_list(self):
        import tempfile
        from evalasr import Evaluator
        ev = Evaluator(entity_list=[['short']])
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        with tempfile.TemporaryDirectory() as outdir:
            result.save(outdir)
            files = set(os.listdir(outdir))
        assert 'entities.txt' in files

    def test_entities_file_absent_without_entity_list(self):
        import tempfile
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        with tempfile.TemporaryDirectory() as outdir:
            result.save(outdir)
            files = set(os.listdir(outdir))
        assert 'entities.txt' not in files

    def test_metrics_txt_contains_wer_line(self):
        import tempfile
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        with tempfile.TemporaryDirectory() as outdir:
            result.save(outdir)
            content = open(os.path.join(outdir, 'metrics.txt')).read()
        assert 'WER:' in content

    def test_per_utt_csv_has_correct_row_count(self):
        import tempfile, csv
        from evalasr import Evaluator
        ev = Evaluator()
        result = ev.evaluate_files(REF_ARK, HYP_ARK, isark=True)
        with tempfile.TemporaryDirectory() as outdir:
            result.save(outdir)
            rows = list(csv.DictReader(open(os.path.join(outdir, 'evaluation_per_utt.csv'))))
        assert len(rows) == 4  # 4 utterances in the fixture


class TestEvaluationResultToDataframe:
    """EvaluationResult.to_dataframe() — shape, columns, and values."""

    def _result(self, refs, hyps, **kwargs):
        from evalasr import Evaluator
        return Evaluator(**kwargs).evaluate(refs, hyps)

    def test_returns_dataframe(self):
        import pandas as pd
        result = self._result(['hello world'], ['helo world'])
        assert isinstance(result.to_dataframe(), pd.DataFrame)

    def test_row_count_matches_utterances(self):
        result = self._result(['hello world', 'yes no', 'foo bar'], ['hello world', 'yes no', 'foo bar'])
        assert len(result.to_dataframe()) == 3

    def test_expected_columns_present(self):
        df = self._result(['hello world'], ['helo world']).to_dataframe()
        for col in ('utt_id', 'ref', 'hyp', 'wer', 'mer', 'ser', 'wip', 'wil',
                    'ins', 'dels', 'subs', 'correct'):
            assert col in df.columns, f'missing column: {col}'

    def test_utt_ids_preserved(self):
        from evalasr import Evaluator
        result = Evaluator().evaluate(['hello'], ['hello'], utt_ids=['my_utt'])
        assert result.to_dataframe()['utt_id'].iloc[0] == 'my_utt'

    def test_wer_values_correct(self):
        # 1 sub / 2 ref words = 50.0
        result = self._result(['hello world'], ['helo world'])
        assert result.to_dataframe()['wer'].iloc[0] == 50.0

    def test_semdist_column_absent_without_flag(self):
        df = self._result(['hello world'], ['helo world']).to_dataframe()
        assert 'semdist' not in df.columns

    def test_numeric_columns_are_float_or_int(self):
        import pandas as pd
        df = self._result(['hello world', 'yes no'], ['helo world', 'yes no']).to_dataframe()
        for col in ('wer', 'mer', 'wip', 'wil'):
            assert pd.api.types.is_float_dtype(df[col]), f'{col} should be float'
