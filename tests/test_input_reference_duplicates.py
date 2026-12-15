"""Regression coverage for input failures, reference checks and coordinate drops."""

import gzip
import json
import shutil
import warnings

import numpy as np
import pysam
import pytest
from conftest import ALT_OF, _bgzip_and_index, _row, _vcf_text
from sv_helpers import write_fasta

from hottools import ReferenceOnlyWarning, VariantInputError
from hottools.cli import main
from hottools.pipeline import RunConfig, run_hottools
from hottools.regions import Region
from hottools.variants import EmptyRegionWarning


def config(tmp_path, vcf, fasta, **options):
    values = dict(
        vcf_path=str(vcf),
        fasta_path=str(fasta),
        output_path=str(tmp_path / "output.npy"),
        region=Region("chr1", 1, 40),
        batch_size=1,
    )
    values.update(options)
    return RunConfig(**values)


def make_vcf(tmp_path, seq, genotypes, name="input"):
    text = _vcf_text([_row(10, seq[9], ALT_OF[seq[9]], genotypes)])
    return _bgzip_and_index(text, tmp_path / f"{name}.vcf.gz")


@pytest.mark.parametrize("with_index", [False, True])
def test_ordinary_gzip_fails_before_output(
    tmp_path, reference_sequence, fasta_path, with_index
):
    valid = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    plain_gzip = tmp_path / "ordinary.vcf.gz"
    with gzip.open(valid, "rb") as source, gzip.open(plain_gzip, "wb") as target:
        shutil.copyfileobj(source, target)
    if with_index:
        shutil.copyfile(str(valid) + ".tbi", str(plain_gzip) + ".tbi")
    with pytest.raises(VariantInputError, match="ordinary gzip"):
        run_hottools(config(tmp_path, plain_gzip, fasta_path))
    assert not (tmp_path / "output.npy").exists()
    assert not (tmp_path / "output.npy.metadata.json").exists()


@pytest.mark.parametrize("failure", ["missing-index", "bad-index", "missing-input"])
def test_input_failures_preserve_existing_output(
    tmp_path, reference_sequence, fasta_path, failure
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    index = tmp_path / "input.vcf.gz.tbi"
    if failure == "missing-index":
        index.unlink()
    elif failure == "bad-index":
        index.write_bytes(b"not an index")
    else:
        vcf.unlink()
    output = tmp_path / "output.npy"
    np.save(output, np.array([42]))
    original = output.read_bytes()
    with pytest.raises(VariantInputError, match="Cannot open indexed variant input"):
        run_hottools(config(tmp_path, vcf, fasta_path, overwrite="replace"))
    assert output.read_bytes() == original
    assert not (tmp_path / "output.npy.metadata.json").exists()


def test_region_iterator_error_fails_before_output(
    tmp_path, reference_sequence, fasta_path, monkeypatch
):
    import hottools.variants as module

    vcf = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    original_vcf = module.VCF

    class BrokenReader:
        def __init__(self, *args, **kwargs):
            self.reader = original_vcf(*args, **kwargs)

        def __getattr__(self, key):
            return getattr(self.reader, key)

        def __call__(self, region):
            yield next(self.reader(region))
            raise OSError("simulated region read failure")

    monkeypatch.setattr(module, "VCF", BrokenReader)
    with pytest.raises(VariantInputError, match="simulated region read failure"):
        run_hottools(config(tmp_path, vcf, fasta_path))
    assert not (tmp_path / "output.npy").exists()


@pytest.mark.parametrize("fmt", ["tbi", "csi", "bcf"])
def test_valid_index_types(tmp_path, reference_sequence, fasta_path, fmt):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    if fmt == "csi":
        (tmp_path / "input.vcf.gz.tbi").unlink()
        pysam.tabix_index(str(vcf), preset="vcf", csi=True, force=True)
    elif fmt == "bcf":
        from pysam import bcftools

        bcf = tmp_path / "input.bcf"
        with pysam.VariantFile(str(vcf)) as source:
            with pysam.VariantFile(str(bcf), "wb", header=source.header) as target:
                for record in source:
                    target.write(record)
        bcftools.index(str(bcf))
        vcf = bcf
    meta = run_hottools(config(tmp_path, vcf, fasta_path))
    assert meta["variant_kept"] == 1
    assert meta["output_matches_reference"] is False


def test_empty_region_is_distinct_from_input_error(
    tmp_path, reference_sequence, fasta_path
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta = run_hottools(config(
            tmp_path, vcf, fasta_path, region=Region("chr1", 100, 120)
        ))
    assert meta["variant_records_seen"] == 0
    assert meta["output_matches_reference"] is True
    assert any(issubclass(w.category, EmptyRegionWarning) for w in caught)
    assert any(issubclass(w.category, ReferenceOnlyWarning) for w in caught)
    with pytest.raises(ValueError, match="No usable variants"):
        run_hottools(config(
            tmp_path, vcf, fasta_path, region=Region("chr1", 100, 120),
            output_path=str(tmp_path / "strict.npy"), strict=True,
        ))
    assert not (tmp_path / "strict.npy").exists()


@pytest.mark.parametrize("mode", ["dosage", "consensus", "haplotypes"])
@pytest.mark.parametrize("layout", ["samples_first", "channels_first"])
@pytest.mark.parametrize("strand", ["+", "-"])
def test_reference_warning_uses_final_output(
    tmp_path, reference_sequence, fasta_path, mode, layout, strand
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|0"] * 4)
    with pytest.warns(ReferenceOnlyWarning, match="matches the reference"):
        meta = run_hottools(config(
            tmp_path, vcf, fasta_path, mode=mode, output_layout=layout,
            region=Region("chr1", 1, 40, strand),
        ))
    assert meta["variant_kept"] == 1
    assert meta["output_matches_reference"] is True
    saved = json.loads((tmp_path / "output.npy.metadata.json").read_text())
    assert saved["output_matches_reference"] is True


def test_consensus_reference_policy_can_remove_all_alt_differences(
    tmp_path, reference_sequence, fasta_path
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|1"] * 4)
    with pytest.warns(ReferenceOnlyWarning):
        meta = run_hottools(config(
            tmp_path, vcf, fasta_path, mode="consensus", het_policy="reference"
        ))
    assert meta["output_matches_reference"] is True


@pytest.mark.parametrize("genotypes", [
    ["0|0", "0|0", "0|0", "0|1"],
    ["0|0", "0|0", "0|0", ".|."],
])
def test_late_alt_or_missing_batch_prevents_reference_warning(
    tmp_path, reference_sequence, fasta_path, genotypes
):
    vcf = make_vcf(tmp_path, reference_sequence, genotypes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta = run_hottools(config(tmp_path, vcf, fasta_path))
    assert meta["output_matches_reference"] is False
    assert not any(issubclass(w.category, ReferenceOnlyWarning) for w in caught)
    assert meta["variant_missing_genotypes"] == int(genotypes[-1] == ".|.")


def test_masked_output_is_not_identical_to_original_fasta(
    tmp_path, reference_sequence, fasta_path
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|0"] * 4)
    mask = tmp_path / "mask.bed"
    mask.write_text("chr1\t1\t2\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta = run_hottools(config(tmp_path, vcf, fasta_path, mask_path=str(mask)))
    assert meta["output_matches_reference"] is False
    assert not any(issubclass(w.category, ReferenceOnlyWarning) for w in caught)


def test_structural_edit_can_still_produce_reference_sequence(tmp_path):
    fasta = write_fasta(tmp_path / "ref.fa", "A" * 200)
    vcf = _bgzip_and_index(
        _vcf_text([_row(10, "AA", "A", ["1|1"] * 4)]),
        tmp_path / "deletion.vcf.gz",
    )
    with pytest.warns(ReferenceOnlyWarning):
        meta = run_hottools(config(
            tmp_path, vcf, fasta, mode="haplotypes", variant_classes="all"
        ))
    assert meta["structural_edits"] > 0
    assert meta["output_matches_reference"] is True


def test_dry_run_does_not_claim_to_check_output(
    tmp_path, reference_sequence, fasta_path
):
    vcf = make_vcf(tmp_path, reference_sequence, ["0|0"] * 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta = run_hottools(config(tmp_path, vcf, fasta_path, dry_run=True))
    assert "output_matches_reference" not in meta
    assert not any(issubclass(w.category, ReferenceOnlyWarning) for w in caught)


@pytest.mark.parametrize("mode", ["dosage", "consensus", "haplotypes"])
def test_drop_all_records_before_variant_class_filter(
    tmp_path, reference_sequence, fasta_path, mode
):
    seq = reference_sequence
    rows = [
        _row(10, seq[9], ALT_OF[seq[9]], ["1|0"] * 4),
        _row(10, seq[9], seq[9] + "AAA", ["0|1"] * 4),
        _row(10, seq[9], ALT_OF[seq[9]], ["0|0"] * 4),
        _row(20, seq[19], ALT_OF[seq[19]], ["0|1"] * 4),
    ]
    vcf = _bgzip_and_index(_vcf_text(rows), tmp_path / "drop.vcf.gz")
    meta = run_hottools(config(
        tmp_path, vcf, fasta_path, mode=mode, duplicate_position_policy="drop"
    ))
    assert meta["variant_records_seen"] == 4
    assert meta["variant_duplicate_positions_removed"] == 1
    assert meta["variant_duplicate_records_removed"] == 3
    assert meta["variant_duplicate_positions_resolved"] == 0
    assert meta["variant_records_genotyped"] == 1
    assert meta["variant_kept"] == 1
    assert meta["duplicate_position_policy"] == "drop"
    output = np.load(tmp_path / "output.npy")
    expected_ref = np.eye(4)[list("ACGT").index(seq[9])]
    np.testing.assert_array_equal(
        output[..., 9, :], np.broadcast_to(expected_ref, output[..., 9, :].shape)
    )


@pytest.mark.parametrize("site_filter", ["pass", "qual", "biallelic", "af"])
def test_drop_detects_duplicates_before_site_filters(
    tmp_path, reference_sequence, fasta_path, site_filter
):
    seq = reference_sequence
    first = _row(10, seq[9], ALT_OF[seq[9]], ["1|0"] * 4)
    second = _row(10, seq[9], ALT_OF[seq[9]], ["0|1"] * 4)
    options = dict(duplicate_position_policy="drop")
    if site_filter == "pass":
        second = second.replace("\tPASS\t", "\tLowQual\t")
        options["pass_only"] = True
    elif site_filter == "qual":
        second = second.replace("\t.\tPASS\t", "\t0\tPASS\t")
        first = first.replace("\t.\tPASS\t", "\t50\tPASS\t")
        options["min_qual"] = 20
    elif site_filter == "biallelic":
        second = second.replace(ALT_OF[seq[9]] + "\t.", "C,G,T\t.")
        options["biallelic_only"] = True
    else:
        second = _row(10, seq[9], ALT_OF[seq[9]], ["0|0"] * 4)
        options.update(min_af=0.1, af_source="samples")
    text = _vcf_text([first, second])
    text = text.replace(
        "##fileformat=VCFv4.2\n",
        '##fileformat=VCFv4.2\n##FILTER=<ID=LowQual,Description="Low quality">\n',
    )
    vcf = _bgzip_and_index(text, tmp_path / "filters.vcf.gz")
    with pytest.warns(ReferenceOnlyWarning):
        meta = run_hottools(config(tmp_path, vcf, fasta_path, **options))
    assert meta["variant_records_seen"] == 2
    assert meta["variant_duplicate_positions_removed"] == 1
    assert meta["variant_duplicate_records_removed"] == 2
    assert meta["variant_kept"] == 0


def test_cli_exposes_drop_policy(tmp_path, reference_sequence, fasta_path):
    seq = reference_sequence
    rows = [_row(10, seq[9], ALT_OF[seq[9]], ["0|1"] * 4)] * 2
    vcf = _bgzip_and_index(_vcf_text(rows), tmp_path / "cli.vcf.gz")
    with pytest.warns(ReferenceOnlyWarning):
        result = main([
            str(vcf), "--reference", str(fasta_path),
            "--region", "chr1:1-40", "--duplicate-position-policy", "drop",
            "--output", str(tmp_path / "cli.npy"),
        ])
    assert result == 0
    saved = json.loads((tmp_path / "cli.npy.metadata.json").read_text())
    assert saved["variant_duplicate_records_removed"] == 2


def test_invalid_duplicate_policy_rejected_before_io():
    with pytest.raises(ValueError, match="duplicate_position_policy"):
        RunConfig(
            "missing.vcf.gz", "missing.fa", Region("chr1", 1, 40), "out.npy",
            duplicate_position_policy="first",
        ).validate()


def test_drop_counts_eighteen_coordinates_and_thirtysix_records(
    tmp_path, reference_sequence, fasta_path
):
    rows = []
    for pos in range(10, 28):
        row = _row(pos, reference_sequence[pos - 1],
                   ALT_OF[reference_sequence[pos - 1]], ["0|1"] * 4)
        rows.extend([row, row])
    vcf = _bgzip_and_index(_vcf_text(rows), tmp_path / "eighteen.vcf.gz")
    with pytest.warns(ReferenceOnlyWarning):
        meta = run_hottools(config(
            tmp_path, vcf, fasta_path, duplicate_position_policy="drop"
        ))
    assert meta["variant_duplicate_positions_removed"] == 18
    assert meta["variant_duplicate_records_removed"] == 36
    assert meta["variant_records_seen"] == 36
    assert meta["variant_kept"] == 0


def test_keep_default_and_explicit_keep_match(
    tmp_path, reference_sequence, fasta_path
):
    seq = reference_sequence
    alternatives = [base for base in "ACGT" if base != seq[9]]
    rows = [
        _row(10, seq[9], alternatives[0], ["1|0"] * 4),
        _row(10, seq[9], alternatives[1], ["0|1"] * 4),
    ]
    vcf = _bgzip_and_index(_vcf_text(rows), tmp_path / "keep.vcf.gz")
    default = run_hottools(config(tmp_path, vcf, fasta_path))
    explicit = run_hottools(config(
        tmp_path, vcf, fasta_path, duplicate_position_policy="keep",
        output_path=str(tmp_path / "explicit.npy"),
    ))
    np.testing.assert_array_equal(
        np.load(tmp_path / "output.npy"), np.load(tmp_path / "explicit.npy")
    )
    assert default["variant_duplicate_positions_resolved"] == 1
    assert explicit["variant_duplicate_positions_resolved"] == 1
    with pytest.warns(ReferenceOnlyWarning):
        dropped = run_hottools(config(
            tmp_path, vcf, fasta_path, duplicate_position_policy="drop",
            output_path=str(tmp_path / "dropped.npy"),
        ))
    assert dropped["variant_duplicate_records_removed"] == 2


def test_dropped_deletions_do_not_enlarge_working_window(
    tmp_path, reference_sequence, fasta_path
):
    seq = reference_sequence
    rows = [
        _row(10, seq[9:16], seq[9], ["1|0"] * 4),
        _row(10, seq[9], ALT_OF[seq[9]], ["0|1"] * 4),
        _row(20, seq[19], ALT_OF[seq[19]], ["0|1"] * 4),
    ]
    vcf = _bgzip_and_index(_vcf_text(rows), tmp_path / "structural_drop.vcf.gz")
    meta = run_hottools(config(
        tmp_path, vcf, fasta_path, mode="haplotypes",
        variant_classes="all", duplicate_position_policy="drop",
    ))
    assert meta["variant_duplicate_records_removed"] == 2
    assert meta["structural_edits"] == 0
    assert meta["working_start"] == 1
    assert meta["working_end"] == 40


@pytest.mark.parametrize("fmt", ["vcf", "bcf"])
def test_corrupt_bgzf_region_cannot_silently_return_partial_variants(tmp_path, fmt):
    import random

    from pysam import bcftools

    rng = random.Random(1)
    sample_names = [f"S{i}" for i in range(100)]
    rows = [
        _row(pos, "A", "G", rng.choices(["0|0", "0|1", "1|0", "1|1"], k=100))
        for pos in range(1, 3001)
    ]
    text = _vcf_text(rows, samples=sample_names).replace(
        "length=200", "length=5000"
    )
    vcf = _bgzip_and_index(text, tmp_path / "corrupt.vcf.gz")
    if fmt == "bcf":
        bcf = tmp_path / "corrupt.bcf"
        with pysam.VariantFile(str(vcf)) as source:
            with pysam.VariantFile(str(bcf), "wb", header=source.header) as target:
                for record in source:
                    target.write(record)
        bcftools.index(str(bcf))
        vcf = bcf

    data = bytearray(vcf.read_bytes())
    # Corrupt the CRC of the fourth BGZF block, leaving the header
    # and index readable and some valid records before the failure.
    offset = 0
    for _ in range(3):
        offset += int.from_bytes(data[offset + 16:offset + 18], "little") + 1
    block_size = int.from_bytes(data[offset + 16:offset + 18], "little") + 1
    data[offset + block_size - 8] ^= 0xFF
    vcf.write_bytes(data)

    fasta = write_fasta(tmp_path / "long.fa", "A" * 5000)
    with pytest.raises(VariantInputError, match="Failed to read variant input"):
        run_hottools(config(
            tmp_path, vcf, fasta, region=Region("chr1", 1, 3000)
        ))
    assert not (tmp_path / "output.npy").exists()
