from __future__ import annotations

import gzip
import warnings
from pathlib import Path

import numpy as np
import pytest

from infer_sex import (
    AlgorithmConstants,
    Chromosome,
    EvidenceReport,
    GenomeBuild,
    InferenceConfig,
    InferenceResult,
    InferredSex,
    InvalidPlatformCounts,
    ObservedExceedsAttempted,
    PlatformDefinition,
    SexInferenceAccumulator,
    SexInferer,
    VariantInfo,
    infer_from_plink,
    infer_from_records,
    infer_from_vcf,
    platform_from_bim,
    platform_from_vcf,
)

B38 = AlgorithmConstants.from_build("build38")
X_NON_PAR_POS = B38.non_par_x[0] + 100
X_PAR_POS = B38.par1_x[0] + 100
Y_NON_PAR_POS = B38.non_par_y[0] + 100
Y_PAR_POS = B38.par1_y[0] + 100

PLATFORM = PlatformDefinition(n_attempted_autosomes=2_000, n_attempted_y_nonpar=1_000)


def accumulator(platform=PLATFORM):
    return SexInferenceAccumulator(InferenceConfig(GenomeBuild.BUILD38, platform))


def finish(auto, x, y, *, x_step=100_000):
    """`auto`, `x` and `y` are (attempted, called, one in how many is heterozygous, or 0)."""
    acc = accumulator(PlatformDefinition(auto[0], y[0]))
    for chrom, start, step, (_, called, het_every) in [
        (Chromosome.AUTOSOME, 1_000_000, 1, auto),
        (Chromosome.X, X_NON_PAR_POS, x_step, x),
        (Chromosome.Y, Y_NON_PAR_POS, 10_000, y),
    ]:
        for i in range(called):
            acc.add(chrom, start + step * i, het_every > 0 and i % het_every == 0)
    return acc.finish()


def test_genome_build_parses_aliases():
    for alias in ["hg19", "GRCh37", "build37", "BUILD37", "37", "Hg19"]:
        assert GenomeBuild.parse(alias) is GenomeBuild.BUILD37
    for alias in ["hg38", "GRCh38", "build38", "Build_38", "38", "grch-38", GenomeBuild.BUILD38]:
        assert GenomeBuild.parse(alias) is GenomeBuild.BUILD38
    with pytest.raises(ValueError):
        GenomeBuild.parse("hg42")


def test_regions_include_their_first_and_last_position():
    for name in ("37", "38"):
        c = AlgorithmConstants.from_build(name)
        for par1, non_par, par2, in_par, in_non_par in [
            (c.par1_x, c.non_par_x, c.par2_x, c.is_in_x_par, c.is_in_x_non_par),
            (c.par1_y, c.non_par_y, c.par2_y, c.is_in_y_par, c.is_in_y_non_par),
        ]:
            assert all(in_par(pos) and not in_non_par(pos) for pos in (*par1, *par2))
            assert all(in_non_par(pos) and not in_par(pos) for pos in non_par)
            assert not in_par(par1[0] - 1) and not in_par(par2[1] + 1)


# Chromosome counts and calls; from the third on, the samples are those of src/lib.rs.
@pytest.mark.parametrize(
    "auto, x, y, x_copies, has_y, call",
    [
        ((2_000, 1_500, 4), (500, 500, 1), (1_000, 0, 0), 2, False, InferredSex.FEMALE),
        ((2_000, 1_500, 4), (500, 500, 0), (1_000, 700, 0), 1, True, InferredSex.MALE),
        # Without Y loci, X decides.
        ((1_000, 500, 2), (200, 200, 1), (0, 0, 0), 2, None, InferredSex.FEMALE),
        ((1_000, 500, 2), (200, 200, 0), (0, 0, 0), 1, None, InferredSex.MALE),
        # A handful of loci is not a call.
        ((1_000, 1_000, 3), (5, 5, 0), (2, 0, 0), None, None, InferredSex.INDETERMINATE),
        ((1_000, 1_000, 3), (5, 5, 1), (2, 1, 0), None, None, InferredSex.INDETERMINATE),
        # X and Y contradict each other.
        ((1_000, 990, 3), (500, 500, 0), (100, 2, 0), 1, False, InferredSex.INDETERMINATE),
        ((1_000, 990, 3), (500, 500, 3), (100, 95, 0), 2, True, InferredSex.INDETERMINATE),
        # A missing Y alone is not a woman.
        ((1_000, 990, 3), (5, 5, 0), (100, 2, 0), None, False, InferredSex.INDETERMINATE),
        # Stray Y calls in a list of variants do not make a woman a man.
        ((1_000, 1_000, 2), (500, 500, 2), (40, 40, 0), 2, None, InferredSex.FEMALE),
        # Autosomes alone say nothing.
        ((2_000, 500, 2), (0, 0, 0), (1_000, 0, 0), None, None, InferredSex.INDETERMINATE),
    ],
)
def test_calls(auto, x, y, x_copies, has_y, call):
    result = finish(auto, x, y)
    assert (result.report.x_copies, result.report.has_y) == (x_copies, has_y)
    assert result.final_call is call


@pytest.mark.parametrize("het_every", [0, 1])
def test_neighbouring_loci_are_one_observation(het_every):
    result = finish((1_000, 1_000, 3), (500, 500, het_every), (0, 0, 0), x_step=1)
    assert result.final_call is InferredSex.INDETERMINATE


@pytest.mark.parametrize("scale", [1, 2, 5])
def test_measurements_do_not_depend_on_the_size_of_the_platform(scale):
    report = finish(
        (1_000 * scale, 800 * scale, 4), (100 * scale, 100 * scale, 2), (500 * scale, 350 * scale, 0)
    ).report
    assert report.y_genome_density == pytest.approx(0.7 / 0.8)
    assert report.x_autosome_het_ratio == pytest.approx(0.5 / 0.25)
    assert report.composite_sex_index == pytest.approx(0.7 / 0.8 / 2)


def test_par_variants_do_not_influence_non_par_metrics():
    acc = accumulator()
    acc.add_batch([0] * 1_500, range(1_500), [True] * 1_500)
    acc.add_batch([1] * 500, [X_PAR_POS] * 500, [True] * 500)
    acc.add_batch([2] * 500, [Y_PAR_POS] * 500, [False] * 500)
    report = acc.finish().report
    assert (report.x_par_valid_count, report.y_par_valid_count) == (500, 500)
    assert (report.x_non_par_valid_count, report.y_non_par_valid_count) == (0, 0)
    assert report.x_autosome_het_ratio is None
    assert report.y_genome_density == 0.0


def test_unusable_platforms_are_errors():
    with pytest.raises(InvalidPlatformCounts):
        PlatformDefinition(n_attempted_autosomes=-1, n_attempted_y_nonpar=10)
    with pytest.raises(InvalidPlatformCounts):
        finish((0, 0, 0), (1, 1, 1), (10, 0, 0))
    with pytest.raises(ObservedExceedsAttempted, match="autosomal"):
        finish((5, 10, 0), (0, 0, 0), (0, 0, 0))
    with pytest.raises(ObservedExceedsAttempted, match="Y non-PAR"):
        finish((5, 5, 0), (0, 0, 0), (1, 2, 0))


def test_add_batch_matches_streaming_path():
    rng = np.random.default_rng(0)
    n = 5_000
    codes = rng.choice([0, 1, 2], size=n, p=[0.85, 0.1, 0.05])
    pos = rng.integers(low=1_000_000, high=100_000_000, size=n)
    het = rng.random(n) < 0.25
    stream, batch = (accumulator(PlatformDefinition(5_000, 1_000)) for _ in range(2))
    stream.add_variants(map(VariantInfo, codes, pos, het))
    batch.add_batch(codes, pos, het)
    assert stream.snapshot() == batch.snapshot()
    assert stream.finish() == batch.finish()


@pytest.mark.parametrize(
    "chroms",
    [
        ["1", "X", "chrY", "MT", "GL000001.1", "22"],
        np.array([b"1", b"X", b"chrY", b"MT", b"GL000001.1", b"22"]),
        ["autosome", "x", "y", "M", "chrUn", "autosome"],
        [Chromosome.AUTOSOME, Chromosome.X, Chromosome.Y, "MT", "*", Chromosome.AUTOSOME],
        np.array([Chromosome.AUTOSOME, Chromosome.X, Chromosome.Y, "MT", None, "1"], dtype=object),
        np.array([0, 1, 2, -1, 256, 0]),
    ],
)
def test_add_batch_takes_names_enums_and_codes_and_ignores_other_contigs(chroms):
    pos = [1_000_000, X_NON_PAR_POS, Y_NON_PAR_POS, 100, 1, 5_000]
    acc = accumulator().add_batch(chroms, pos, [False, True, False, False, False, True])
    assert acc.snapshot() == EvidenceReport(
        auto_valid_count=2,
        auto_het_count=1,
        x_non_par_valid_count=1,
        x_non_par_het_count=1,
        y_non_par_valid_count=1,
    )


def test_every_path_reads_plink_chromosome_codes():
    chroms = ["1", "23", "24", "25", "26", "chrM"]
    positions = [1_000_000, X_NON_PAR_POS, Y_NON_PAR_POS, X_PAR_POS, 100, 100]
    hets = [False, True, False, True, True, True]
    batch = accumulator().add_batch(chroms, positions, hets)
    stream = accumulator()
    for row in zip(chroms, positions, hets):
        stream.add(*row)
    assert batch.snapshot() == stream.snapshot()
    assert batch.snapshot() == EvidenceReport(
        auto_valid_count=1,
        x_non_par_valid_count=1,
        x_non_par_het_count=1,
        x_par_valid_count=1,
        x_par_het_count=1,
        y_non_par_valid_count=1,
    )


def test_malformed_variants_are_errors():
    with pytest.raises(ValueError, match="same length"):
        accumulator().add_batch([0, 0], [1, 2, 3], [False, True, False])
    with pytest.raises(ValueError, match="GL000001.1"):
        accumulator().add("GL000001.1", 100, False)
    with pytest.raises(ValueError, match="non-negative"):
        VariantInfo(chrom=Chromosome.X, pos=-1, is_heterozygous=True)


def test_infer_from_records():
    autosomal = [("1", 1_000_000 + i, i % 4 == 0) for i in range(1_500)]
    x = [(Chromosome.X, X_NON_PAR_POS + 100_000 * i, True) for i in range(500)]
    assert SexInferer("hg38", PLATFORM).infer_from_records(autosomal + x).is_female
    y = [("Y", Y_NON_PAR_POS + i, False) for i in range(500)]
    assert infer_from_records(autosomal + y, build="GRCh38", platform=PLATFORM).is_male


def test_result_helpers():
    for sex in InferredSex:
        result = InferenceResult(sex, EvidenceReport())
        helpers = (result.is_male, result.is_female, result.is_indeterminate)
        assert helpers == tuple(sex is other for other in InferredSex)
    report = EvidenceReport(auto_valid_count=10, auto_het_count=2).as_dict()
    assert (report["auto_valid_count"], report["auto_het_count"]) == (10, 2)
    assert report["composite_sex_index"] is None


def write_vcf(path: Path, rows, samples=("S",)):
    """`rows` are (chromosome, position, genotype of each sample)."""
    columns = ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
    lines = ["##fileformat=VCFv4.5", "\t".join([*columns, *(["FORMAT", *samples] if samples else [])])]
    for chrom, pos, *genotypes in rows:
        fields = [chrom, str(pos), ".", "A", "G", ".", ".", "."]
        lines.append("\t".join([*fields, *(["GT", *genotypes] if samples else [])]))
    with (gzip.open if path.suffix == ".gz" else open)(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return path


def test_infer_from_vcf(tmp_path):
    autosomal = [("1", 1_000_000 + i, "0/1" if i % 4 == 0 else "0/0") for i in range(1_500)]
    x = [("X", X_NON_PAR_POS + 100_000 * i, "0/1") for i in range(500)]
    vcf = write_vcf(tmp_path / "sample.vcf", autosomal + x)
    result = infer_from_vcf(vcf, build="hg38", platform=PLATFORM)
    assert result.is_female
    assert result.report.x_non_par_het_count == 500
    assert infer_from_vcf(vcf, build="hg38", platform=PLATFORM, chunk_size=7) == result


def test_infer_from_vcf_gzip_and_phased_and_missing(tmp_path):
    rows = [("chr1", 1_000_000 + i, "0|0") for i in range(1_500)]
    rows += [("chrX", X_NON_PAR_POS + i, "0|0") for i in range(20)]
    rows += [("chrY", Y_NON_PAR_POS + i, "0") for i in range(700)]
    rows += [("chr2", 2_000_000 + i, "./.") for i in range(100)]
    vcf = write_vcf(tmp_path / "sample.vcf.gz", rows)
    result = infer_from_vcf(vcf, build="hg38", platform=PLATFORM)
    assert result.is_male
    assert result.report.auto_valid_count == 1_500


def test_vcf_4_4_genotypes_with_a_leading_separator_are_read(tmp_path):
    rows = [("1", 100, "/0/1"), ("1", 101, "|1|1"), ("Y", Y_NON_PAR_POS, "|1")]
    vcf = write_vcf(tmp_path / "sample.vcf", rows)
    report = infer_from_vcf(vcf, build="hg38", platform=PLATFORM).report
    assert (report.auto_valid_count, report.auto_het_count) == (2, 1)
    assert report.y_non_par_valid_count == 1


def test_infer_from_vcf_selects_the_sample(tmp_path):
    rows = [("1", 1, "0/0", "0/1"), ("X", X_NON_PAR_POS, "0/0", "1/1")]
    vcf = write_vcf(tmp_path / "multi.vcf", rows, samples=("A", "B"))

    def hets(**sample):
        return infer_from_vcf(vcf, build="hg38", platform=PLATFORM, **sample).report.auto_het_count

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert [hets(sample=sample) for sample in ("A", "B", 0, 1)] == [0, 1, 0, 1]
    # The warning names the sample, so that a wrong call can be traced.
    with pytest.warns(UserWarning, match="'A'"):
        assert hets() == 0
    with pytest.raises(KeyError, match="NONESUCH"):
        hets(sample="NONESUCH")
    with pytest.raises(IndexError):
        hets(sample=2)


def write_plink(prefix: Path, variants, samples):
    """`variants` are (chromosome, position, code of each sample): 0 or 3 homozygous, 1 missing, 2 het."""
    bim = [f"{chrom}\trs\t0\t{pos}\tA\tG\n" for chrom, pos, *_ in variants]
    prefix.with_suffix(".bim").write_text("".join(bim))
    fam = [f"FAM\t{sample}\t0\t0\t0\t-9\n" for sample in samples]
    prefix.with_suffix(".fam").write_text("".join(fam))
    bed = bytearray(b"\x6c\x1b\x01")
    for _, _, *codes in variants:
        for first in range(0, len(codes), 4):
            bed.append(sum(code << 2 * i for i, code in enumerate(codes[first : first + 4])))
    prefix.with_suffix(".bed").write_bytes(bed)
    return prefix


def test_infer_from_plink_selects_the_sample(tmp_path):
    variants = [("1", 1_000_000 + i, 0, 2, 1, 3, 2) for i in range(1_500)]
    variants += [("X", X_NON_PAR_POS + i, 0, 2, 1, 3, 0) for i in range(500)]
    prefix = write_plink(tmp_path / "ds", variants, samples="ABCDE")
    for sample, (index, autosomal, x) in {
        "A": (0, (1_500, 0), (500, 0)),
        "B": (1, (1_500, 1_500), (500, 500)),
        "C": (2, (0, 0), (0, 0)),
        "D": (3, (1_500, 0), (500, 0)),
        "E": (4, (1_500, 1_500), (500, 0)),
    }.items():
        for key in (sample, index):
            report = infer_from_plink(prefix, build="hg38", platform=PLATFORM, sample=key).report
            assert (report.auto_valid_count, report.auto_het_count) == autosomal
            assert (report.x_non_par_valid_count, report.x_non_par_het_count) == x


@pytest.mark.parametrize("x, y", [("X", "Y"), ("23", "24")])
def test_plink_fileset_with_its_own_platform(tmp_path, x, y):
    """A male and a female from one fileset, in both of PLINK's chromosome spellings."""
    variants = [("1", 1_000_000 + i, 2 * (i % 2), 2 * (i % 2)) for i in range(400)]
    variants += [(x, X_NON_PAR_POS + 250_000 * i, 0, 2 * (i % 2)) for i in range(200)]
    variants += [(y, Y_NON_PAR_POS + i, 0, 1) for i in range(100)]
    # Every autosomal site is called, so counting MT as one would exceed the platform.
    variants += [("26", 100 + i, 0, 0) for i in range(10)]
    prefix = write_plink(tmp_path / "ds", variants, samples="MF")
    platform = platform_from_bim(tmp_path / "ds.bim", build="hg38")
    assert platform == PlatformDefinition(n_attempted_autosomes=400, n_attempted_y_nonpar=100)
    assert infer_from_plink(prefix, build="hg38", platform=platform, sample="M").is_male
    assert infer_from_plink(prefix, build="hg38", platform=platform, sample="F").is_female


def test_plink_files_that_do_not_belong_together_are_rejected(tmp_path):
    prefix = write_plink(tmp_path / "ds", [("1", 100 + i, 0, 2) for i in range(4)], samples="AB")
    bed, bim = (tmp_path / f"ds.{suffix}" for suffix in ("bed", "bim"))
    genotypes, rows = bed.read_bytes(), bim.read_text().splitlines(keepends=True)

    def rejected(match):
        with pytest.raises(ValueError, match=match):
            infer_from_plink(prefix, build="hg38", platform=PLATFORM)

    bed.write_bytes(genotypes[:-1])
    rejected("truncated, or does not match its .bim and .fam")
    bed.write_bytes(b"\x6c\x1b\x00" + genotypes[3:])
    rejected("only variant-major")
    bed.write_bytes(genotypes)
    bim.write_text("".join(rows[:3]))
    rejected("does not match its .bim and .fam")
    bim.write_text("".join([rows[0], "1\trs1\n", *rows[2:]]))
    rejected("line 2 is not a .bim row")


def test_platforms_count_autosomes_and_y_outside_the_par(tmp_path):
    sites = [("1", 1_000 + i) for i in range(5)] + [("chr22", 1_000)] * 2
    sites += [("Y", Y_NON_PAR_POS + i) for i in range(4)]
    sites += [("X", X_NON_PAR_POS), ("Y", Y_PAR_POS), ("MT", 100), ("GL000001.1", 100)]
    counted = PlatformDefinition(n_attempted_autosomes=7, n_attempted_y_nonpar=4)
    write_plink(tmp_path / "panel", sites, samples=[])
    assert platform_from_bim(tmp_path / "panel.bim", build="hg38") == counted
    vcf = write_vcf(tmp_path / "panel.vcf", sites, samples=())
    assert platform_from_vcf(vcf, build="hg38") == counted
