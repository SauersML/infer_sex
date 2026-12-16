"""Core implementation of the infer_sex public API.

Mirrors the Rust crate `infer_sex` (see top-level `src/lib.rs` in this
repo) line-for-line on numerics. Differences:

* Pythonic `enum.Enum` + frozen `@dataclass`es replace the Rust enums/structs.
* Streaming `process_variant` is exposed as `add()`; a numpy-vectorised
  `add_batch()` is provided for high-throughput inputs.
* Convenience constructors read directly from VCF and PLINK fileset prefixes.
"""

from __future__ import annotations

import gzip
import math
import os
import warnings
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Tuple, Union

import numpy as np

# Numbers below are taken verbatim from src/lib.rs::AlgorithmConstants::from_build
# Adjusting them here would diverge Python from Rust — don't, unless you also
# update the Rust crate.

_PAR_COORDS = {
    "build37": dict(
        par1_x=(60_001, 2_699_520),
        non_par_x=(2_699_521, 154_931_043),
        par2_x=(154_931_044, 155_260_560),
        par1_y=(10_001, 2_649_520),
        non_par_y=(2_649_521, 59_034_049),
        par2_y=(59_034_050, 59_363_566),
    ),
    "build38": dict(
        par1_x=(10_001, 2_781_479),
        non_par_x=(2_781_480, 155_701_382),
        par2_x=(155_701_383, 156_030_895),
        par1_y=(10_001, 2_781_479),
        non_par_y=(2_781_480, 56_887_902),
        par2_y=(56_887_903, 57_217_415),
    ),
}
_EPSILON = 1e-9
# src/lib.rs explains these five.
_X_WINDOW = 250_000
_X_HET_RATIO_GAP = (0.2, 0.35)
_Y_DENSITY_GAP = (0.3, 0.6)
_MIN_AUTOSOMAL_HETS = 10
_LOG_ODDS_NEEDED = math.log(1_000)


class GenomeBuild(str, Enum):
    """Genome build whose PAR/non-PAR coordinates the inference will use."""

    BUILD37 = "build37"
    BUILD38 = "build38"

    @classmethod
    def parse(cls, value: Union[str, "GenomeBuild"]) -> "GenomeBuild":
        if isinstance(value, cls):
            return value
        norm = str(value).strip().lower().replace("-", "").replace("_", "")
        aliases = {
            "build37": cls.BUILD37,
            "37": cls.BUILD37,
            "hg19": cls.BUILD37,
            "grch37": cls.BUILD37,
            "build38": cls.BUILD38,
            "38": cls.BUILD38,
            "hg38": cls.BUILD38,
            "grch38": cls.BUILD38,
        }
        try:
            return aliases[norm]
        except KeyError:
            raise ValueError(
                f"Unknown genome build {value!r}; expected one of "
                "'build37'/'hg19'/'grch37' or 'build38'/'hg38'/'grch38'."
            ) from None


class Chromosome(str, Enum):
    """Coarse chromosome classes used by the inference algorithm."""

    AUTOSOME = "autosome"
    X = "x"
    Y = "y"


# Numeric encoding for the vectorised batch path. Keep stable: end-users may
# build batches against these codes.
_CHROM_CODE_AUTO = 0
_CHROM_CODE_X = 1
_CHROM_CODE_Y = 2
_CHROM_CODE_IGNORED = -1


class InferredSex(str, Enum):
    """Final classification produced by `SexInferenceAccumulator.finish`."""

    MALE = "male"
    FEMALE = "female"
    INDETERMINATE = "indeterminate"


class InferenceError(Exception):
    """Base class for all `infer_sex` errors."""


class InvalidPlatformCounts(InferenceError, ValueError):
    """The supplied `PlatformDefinition` is unusable (e.g. zero autosomes)."""


class ObservedExceedsAttempted(InferenceError, ValueError):
    """More variants were observed than the platform definition allows."""


@dataclass(frozen=True)
class PlatformDefinition:
    """Platform-level counts used to normalise observed evidence.

    Both numbers refer to the *attempted* loci that will be streamed in.
    Pre-scan your variant manifest (BIM, VCF, etc.) to populate this — the
    library cannot infer them from the variant stream.
    """

    n_attempted_autosomes: int
    n_attempted_y_nonpar: int

    def __post_init__(self) -> None:
        for name in ("n_attempted_autosomes", "n_attempted_y_nonpar"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise InvalidPlatformCounts(
                    f"{name} must be a non-negative integer, got {value!r}"
                )


@dataclass(frozen=True)
class AlgorithmConstants:
    """PAR/non-PAR ranges for a given build."""

    par1_x: Tuple[int, int]
    non_par_x: Tuple[int, int]
    par2_x: Tuple[int, int]
    par1_y: Tuple[int, int]
    non_par_y: Tuple[int, int]
    par2_y: Tuple[int, int]
    epsilon: float = _EPSILON

    @classmethod
    def from_build(cls, build: Union[str, GenomeBuild]) -> "AlgorithmConstants":
        b = GenomeBuild.parse(build)
        return cls(**_PAR_COORDS[b.value])

    # These take one position or an array of them.

    def is_in_x_par(self, pos):
        return _is_within(pos, self.par1_x) | _is_within(pos, self.par2_x)

    def is_in_x_non_par(self, pos):
        return _is_within(pos, self.non_par_x)

    def is_in_y_par(self, pos):
        return _is_within(pos, self.par1_y) | _is_within(pos, self.par2_y)

    def is_in_y_non_par(self, pos):
        return _is_within(pos, self.non_par_y)


def _is_within(pos, bounds: Tuple[int, int]):
    return (bounds[0] <= pos) & (pos <= bounds[1])


@dataclass(frozen=True)
class VariantInfo:
    """A single observed (i.e. non-missing) variant call."""

    chrom: Chromosome
    pos: int
    is_heterozygous: bool

    def __post_init__(self) -> None:
        if not isinstance(self.chrom, Chromosome):
            object.__setattr__(self, "chrom", _coerce_chromosome(self.chrom))
        if not isinstance(self.pos, (int, np.integer)) or self.pos < 0:
            raise ValueError(f"pos must be a non-negative integer, got {self.pos!r}")
        object.__setattr__(self, "is_heterozygous", bool(self.is_heterozygous))


@dataclass(frozen=True)
class InferenceConfig:
    build: GenomeBuild
    platform: PlatformDefinition


@dataclass
class EvidenceReport:
    """Detailed counts and ratios produced by the algorithm.

    All `*_count` fields are observed counts. Ratios are `None` when not
    computable (typically because a denominator was zero).
    """

    y_genome_density: Optional[float] = None
    x_autosome_het_ratio: Optional[float] = None
    composite_sex_index: Optional[float] = None
    #: 1 or 2, or ``None`` when the X calls do not tell.
    x_copies: Optional[int] = None
    #: Whether a Y chromosome was read, or ``None`` when the Y calls do not tell.
    has_y: Optional[bool] = None

    auto_valid_count: int = 0
    auto_het_count: int = 0
    x_non_par_valid_count: int = 0
    x_non_par_het_count: int = 0
    x_par_valid_count: int = 0
    x_par_het_count: int = 0
    y_non_par_valid_count: int = 0
    y_par_valid_count: int = 0

    def as_dict(self) -> dict:
        """Return a plain dict — handy for JSON / DataFrame round-trips."""
        return asdict(self)


@dataclass(frozen=True)
class InferenceResult:
    final_call: InferredSex
    report: EvidenceReport

    @property
    def is_male(self) -> bool:
        return self.final_call is InferredSex.MALE

    @property
    def is_female(self) -> bool:
        return self.final_call is InferredSex.FEMALE

    @property
    def is_indeterminate(self) -> bool:
        return self.final_call is InferredSex.INDETERMINATE


def _coerce_chromosome(value) -> Chromosome:
    if isinstance(value, Chromosome):
        return value
    if isinstance(value, (int, np.integer)):
        if value not in _CODE_TO_CHROMOSOME:
            raise ValueError(
                f"chromosome code {value!r} is not one of 0 (autosome), 1 (X), 2 (Y)"
            )
        return _CODE_TO_CHROMOSOME[value]
    code = _classify_chromosome_token(value)
    if code == _CHROM_CODE_IGNORED:
        raise ValueError(f"{value!r} is not an autosome, X or Y.")
    return _CODE_TO_CHROMOSOME[code]


_CODE_TO_CHROMOSOME = {
    _CHROM_CODE_AUTO: Chromosome.AUTOSOME,
    _CHROM_CODE_X: Chromosome.X,
    _CHROM_CODE_Y: Chromosome.Y,
}

# PLINK writes the sex chromosomes and mitochondrion as 23 to 26 unless told otherwise. Its 25,
# also written XY, is the pseudoautosomal region, given in X coordinates.
_NAME_TO_CODE = {
    "AUTOSOME": _CHROM_CODE_AUTO,
    **{str(n): _CHROM_CODE_AUTO for n in range(1, 23)},
    "X": _CHROM_CODE_X,
    "23": _CHROM_CODE_X,
    "25": _CHROM_CODE_X,
    "XY": _CHROM_CODE_X,
    "Y": _CHROM_CODE_Y,
    "24": _CHROM_CODE_Y,
}
_MITOCHONDRIAL_NAMES = {"M", "MT", "MITO", "26"}


def _chromosome_name(raw) -> str:
    name = raw.name if isinstance(raw, Chromosome) else str(raw).strip().upper()
    return name[3:] if name.startswith("CHR") else name


def _classify_chromosome_token(raw) -> int:
    """Code of a chromosome in any common spelling; every contig but 1-22, X and Y is ignored."""
    return _NAME_TO_CODE.get(_chromosome_name(raw), _CHROM_CODE_IGNORED)


def _chromosome_codes_from_strings(values: np.ndarray) -> np.ndarray:
    values = values.astype(object).tolist()
    codes = {value: _classify_chromosome_token(value) for value in set(values)}
    return np.array([codes[value] for value in values], dtype=np.int8)


class SexInferenceAccumulator:
    """Streaming accumulator — mirrors `SexInferenceAccumulator` in Rust.

    Build one via `SexInferer.accumulator()` (or directly from a config),
    feed variants in via `add()` / `add_batch()` / `add_variants()`, and
    finalise with `finish()`.
    """

    __slots__ = ("_config", "_constants", "_counts", "_x_windows")

    def __init__(self, config: InferenceConfig) -> None:
        if not isinstance(config, InferenceConfig):
            raise TypeError(f"config must be an InferenceConfig, got {type(config).__name__}")
        self._config = config
        self._constants = AlgorithmConstants.from_build(config.build)
        # In the order of the counts in `EvidenceReport`.
        self._counts = np.zeros(8, dtype=np.int64)
        self._x_windows = set()

    def add(self, chrom, pos: int, is_heterozygous: bool) -> "SexInferenceAccumulator":
        """Add one observation. Returns self for chaining.

        Mitochondrial observations are ignored: the platform counts leave them
        out too. A contig that is not 1-22, X, Y or MT raises `ValueError`.
        """
        if isinstance(chrom, str) and _chromosome_name(chrom) in _MITOCHONDRIAL_NAMES:
            return self
        chrom_obj = _coerce_chromosome(chrom)
        pos_int = int(pos)
        het = 1 if is_heterozygous else 0
        c = self._constants
        if chrom_obj is Chromosome.AUTOSOME:
            self._counts[0] += 1
            self._counts[1] += het
        elif chrom_obj is Chromosome.X:
            if c.is_in_x_par(pos_int):
                self._counts[4] += 1
                self._counts[5] += het
            elif c.is_in_x_non_par(pos_int):
                self._counts[2] += 1
                self._counts[3] += het
                self._x_windows.add(pos_int // _X_WINDOW)
        else:  # Y
            if c.is_in_y_par(pos_int):
                self._counts[7] += 1
            elif c.is_in_y_non_par(pos_int):
                self._counts[6] += 1
        return self

    def add_variants(self, variants: Iterable[VariantInfo]) -> "SexInferenceAccumulator":
        """Add an iterable of `VariantInfo`s. Returns self."""
        for v in variants:
            self.add(v.chrom, v.pos, v.is_heterozygous)
        return self

    def add_batch(
        self,
        chrom,
        pos,
        is_heterozygous,
    ) -> "SexInferenceAccumulator":
        """Add a batch of observations via numpy. Returns self.

        ``chrom`` may be:
          * an int array using codes 0=autosome, 1=X, 2=Y (-1 = ignore), or
          * an array/sequence of strings ('1'..'22', 'X', 'Y', 'chrX', PLINK's '23', ...).

        ``pos`` and ``is_heterozygous`` must be array-likes of the same
        length. Chromosome labels other than 1-22, X and Y are silently
        skipped, as they are when counting the platform.
        """
        pos = np.asarray(pos, dtype=np.int64)
        het = np.asarray(is_heterozygous, dtype=bool)

        chrom_arr = np.asarray(chrom)
        if chrom_arr.dtype.kind in ("U", "S", "O"):
            codes = _chromosome_codes_from_strings(chrom_arr)
        else:
            codes = np.asarray(chrom, dtype=np.int8)

        if pos.shape != codes.shape or het.shape != codes.shape:
            raise ValueError(
                "chrom, pos, and is_heterozygous must all have the same length "
                f"(got {codes.shape}, {pos.shape}, {het.shape})"
            )

        c = self._constants
        autosomal, on_x, on_y = (
            codes == code for code in (_CHROM_CODE_AUTO, _CHROM_CODE_X, _CHROM_CODE_Y)
        )
        x_non_par = on_x & c.is_in_x_non_par(pos)
        x_par = on_x & c.is_in_x_par(pos)
        self._counts += [
            np.count_nonzero(mask)
            for mask in (
                autosomal,
                autosomal & het,
                x_non_par,
                x_non_par & het,
                x_par,
                x_par & het,
                on_y & c.is_in_y_non_par(pos),
                on_y & c.is_in_y_par(pos),
            )
        ]
        self._x_windows.update(np.unique(pos[x_non_par] // _X_WINDOW).tolist())
        return self

    def snapshot(self) -> EvidenceReport:
        """Return current raw counts (does not run the classification)."""
        return EvidenceReport(None, None, None, None, None, *self._counts.tolist())

    def finish(self) -> InferenceResult:
        """Compute the final inference. Does not consume the accumulator."""
        platform = self._config.platform
        c = self._constants
        if platform.n_attempted_autosomes == 0:
            raise InvalidPlatformCounts("n_attempted_autosomes must be > 0")

        report = self.snapshot()

        if report.auto_valid_count > platform.n_attempted_autosomes:
            raise ObservedExceedsAttempted(
                "observed autosomal variants exceed platform definition "
                f"({report.auto_valid_count} > {platform.n_attempted_autosomes})"
            )
        if report.y_non_par_valid_count > platform.n_attempted_y_nonpar:
            raise ObservedExceedsAttempted(
                "observed Y non-PAR variants exceed platform definition "
                f"({report.y_non_par_valid_count} > {platform.n_attempted_y_nonpar})"
            )

        total_sex_observed = (
            report.x_non_par_valid_count
            + report.x_par_valid_count
            + report.y_non_par_valid_count
            + report.y_par_valid_count
        )
        if total_sex_observed == 0:
            return InferenceResult(final_call=InferredSex.INDETERMINATE, report=report)

        y_density: Optional[float]
        if report.auto_valid_count == 0 or platform.n_attempted_y_nonpar == 0:
            y_density = None
        else:
            auto_rate = (report.auto_valid_count + c.epsilon) / platform.n_attempted_autosomes
            y_rate = report.y_non_par_valid_count / platform.n_attempted_y_nonpar
            y_density = y_rate / auto_rate

        x_auto_ratio: Optional[float]
        if report.auto_valid_count == 0 or report.x_non_par_valid_count == 0:
            x_auto_ratio = None
        else:
            auto_het_rate = report.auto_het_count / (report.auto_valid_count + c.epsilon)
            x_het_rate = report.x_non_par_het_count / (report.x_non_par_valid_count + c.epsilon)
            x_auto_ratio = x_het_rate / (auto_het_rate + c.epsilon)

        if y_density is not None and x_auto_ratio is not None:
            composite = y_density / (x_auto_ratio + c.epsilon)
        else:
            composite = None

        report.y_genome_density = y_density
        report.x_autosome_het_ratio = x_auto_ratio
        report.composite_sex_index = composite

        if report.auto_het_count >= _MIN_AUTOSOMAL_HETS and report.x_non_par_valid_count > 0:
            observed = report.x_non_par_het_count / report.x_non_par_valid_count
            two = _side_of_gap(
                observed,
                report.auto_het_count / report.auto_valid_count,
                _X_HET_RATIO_GAP,
                # More heterozygous calls than windows, seen or expected, are one for each window.
                lambda rate: min(
                    report.x_non_par_valid_count, len(self._x_windows) / max(rate, observed)
                ),
            )
            report.x_copies = None if two is None else 1 + two
        # A Y without a missing call may be a list of only those loci that were called.
        if (
            report.y_non_par_valid_count < platform.n_attempted_y_nonpar
            and report.auto_valid_count > 0
        ):
            report.has_y = _side_of_gap(
                report.y_non_par_valid_count / platform.n_attempted_y_nonpar,
                report.auto_valid_count / platform.n_attempted_autosomes,
                _Y_DENSITY_GAP,
                lambda rate: platform.n_attempted_y_nonpar,
            )

        final_call = _CALLS.get((report.x_copies, report.has_y), InferredSex.INDETERMINATE)
        return InferenceResult(final_call=final_call, report=report)


# By the number of X chromosomes and whether there is a Y. Anything else is no call, a missing Y
# alone included: some men have lost it in the sampled tissue.
_CALLS = {
    (1, True): InferredSex.MALE,
    (1, None): InferredSex.MALE,
    (None, True): InferredSex.MALE,
    (2, False): InferredSex.FEMALE,
    (2, None): InferredSex.FEMALE,
}


def _side_of_gap(
    observed: float,
    autosomal: float,
    gap: Tuple[float, float],
    trials: Callable[[float], float],
) -> Optional[bool]:
    """``side_of_gap`` of src/lib.rs."""

    def excludes(other: float) -> bool:
        terms = ((observed, other), (1.0 - observed, 1.0 - other))
        divergence = sum(p * math.log(p / q) for p, q in terms if p > 0.0)
        return trials(other) * divergence >= _LOG_ODDS_NEEDED

    low, high = (edge * autosomal for edge in gap)
    if observed < low and excludes(high):
        return False
    if observed > high and excludes(low):
        return True
    return None


class SexInferer:
    """Convenience façade over `SexInferenceAccumulator`.

    Most users only need this class. Construct once per dataset/platform and
    call one of the `infer_from_*` methods to get an `InferenceResult`.
    """

    def __init__(
        self,
        build: Union[str, GenomeBuild],
        platform: PlatformDefinition,
    ) -> None:
        self.config = InferenceConfig(build=GenomeBuild.parse(build), platform=platform)

    def accumulator(self) -> SexInferenceAccumulator:
        return SexInferenceAccumulator(self.config)

    def infer_from_records(
        self, records: Iterable[Tuple[Union[str, int, Chromosome], int, bool]]
    ) -> InferenceResult:
        """Run inference on an iterable of `(chrom, pos, is_het)` triples."""
        acc = self.accumulator()
        for chrom, pos, is_het in records:
            acc.add(chrom, pos, is_het)
        return acc.finish()

    def infer_from_variants(self, variants: Iterable[VariantInfo]) -> InferenceResult:
        acc = self.accumulator()
        acc.add_variants(variants)
        return acc.finish()

    def infer_from_arrays(
        self, chrom, pos, is_heterozygous
    ) -> InferenceResult:
        """Run inference on parallel arrays (numpy-accelerated)."""
        acc = self.accumulator()
        acc.add_batch(chrom, pos, is_heterozygous)
        return acc.finish()

    def infer_from_vcf(
        self,
        vcf_path: Union[str, os.PathLike],
        *,
        sample: Optional[Union[str, int]] = None,
        chunk_size: int = 50_000,
    ) -> InferenceResult:
        """Infer from a single-sample VCF (.vcf or .vcf.gz).

        If the VCF contains multiple samples, pass ``sample=`` with either
        the sample ID (str) or its 0-based column index (int).
        """
        acc = self.accumulator()
        with _open_text(vcf_path) as f:
            calls = _vcf_calls(f, vcf_path, sample)
            while chunk := list(islice(calls, max(chunk_size, 1))):
                acc.add_batch(*zip(*chunk))
        return acc.finish()

    def infer_from_plink(
        self,
        prefix: Union[str, os.PathLike],
        *,
        sample: Union[str, int] = 0,
    ) -> InferenceResult:
        """Infer from a PLINK 1.9 fileset (``<prefix>.bed/.bim/.fam``).

        ``sample`` is either a sample IID/FID string (matches FAM column 2,
        falls back to column 1) or a 0-based index into the FAM file.
        """
        return self.infer_from_arrays(*_read_plink(prefix, sample))


def infer_from_records(
    records: Iterable[Tuple[Union[str, int, Chromosome], int, bool]],
    *,
    build: Union[str, GenomeBuild],
    platform: PlatformDefinition,
) -> InferenceResult:
    return SexInferer(build, platform).infer_from_records(records)


def infer_from_vcf(
    vcf_path: Union[str, os.PathLike],
    *,
    build: Union[str, GenomeBuild],
    platform: PlatformDefinition,
    sample: Optional[Union[str, int]] = None,
    chunk_size: int = 50_000,
) -> InferenceResult:
    return SexInferer(build, platform).infer_from_vcf(
        vcf_path, sample=sample, chunk_size=chunk_size
    )


def infer_from_plink(
    prefix: Union[str, os.PathLike],
    *,
    build: Union[str, GenomeBuild],
    platform: PlatformDefinition,
    sample: Union[str, int] = 0,
) -> InferenceResult:
    return SexInferer(build, platform).infer_from_plink(prefix, sample=sample)


def _open_text(path: Union[str, os.PathLike]):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return open(p, "r", encoding="utf-8", errors="replace")


def _count_platform(
    sites: Iterable[Tuple[str, str]], build: Union[str, GenomeBuild]
) -> PlatformDefinition:
    """Count autosomal and Y non-PAR sites among `(chromosome, position)` text pairs."""
    constants = AlgorithmConstants.from_build(build)
    n_auto = 0
    n_y_nonpar = 0
    for chrom, pos in sites:
        code = _classify_chromosome_token(chrom)
        if code == _CHROM_CODE_AUTO:
            n_auto += 1
        elif code == _CHROM_CODE_Y and constants.is_in_y_non_par(int(pos)):
            n_y_nonpar += 1
    return PlatformDefinition(
        n_attempted_autosomes=n_auto,
        n_attempted_y_nonpar=n_y_nonpar,
    )


def platform_from_bim(
    bim_path: Union[str, os.PathLike],
    *,
    build: Union[str, GenomeBuild] = GenomeBuild.BUILD38,
) -> PlatformDefinition:
    """Scan a PLINK ``.bim`` and return a ready-to-use ``PlatformDefinition``.

    Counts every row whose chromosome column resolves to an autosome (1–22)
    or to a Y non-PAR position. Anything else (X, Y PAR, M/MT, alt
    contigs) is dropped. The variant set you stream into the matching
    ``SexInferer`` must be derived from the same BIM — or at least share
    the same per-chromosome locus density — otherwise the normalisation
    is meaningless.

    The ``build`` kwarg picks the PAR coordinates used to decide which Y
    rows count as non-PAR; it should match the build of your data.
    """
    return _count_platform(_read_bim(bim_path), build)


def platform_from_vcf(
    vcf_path: Union[str, os.PathLike],
    *,
    build: Union[str, GenomeBuild] = GenomeBuild.BUILD38,
) -> PlatformDefinition:
    """Same idea as ``platform_from_bim`` but for a VCF / VCF.gz.

    Useful when your data is delivered as VCF and you don't have a BIM
    alongside. Reads only the first two columns of each record, so the
    cost is comparable to ``wc -l`` on the file.
    """
    with _open_text(vcf_path) as f:
        rows = (line.split("\t", 2) for line in f if not line.startswith("#"))
        return _count_platform(
            ((row[0], row[1]) for row in rows if len(row) == 3 and row[1].isdigit()), build
        )


def _vcf_calls(
    lines: Iterable[str], vcf_path: Union[str, os.PathLike], sample: Optional[Union[str, int]]
) -> Iterator[Tuple[str, int, bool]]:
    """Yield `(chromosome, position, is_het)` of every record where the sample has a genotype."""
    column: Optional[int] = None
    for line in lines:
        if line.startswith("##"):
            continue
        fields = line.rstrip("\n").split("\t")
        if line.startswith("#CHROM"):
            column = 9 + _sample_index(fields[9:], vcf_path, sample)
            continue
        if column is None:
            raise ValueError(f"{vcf_path}: VCF missing #CHROM header line.")
        if len(fields) <= column:
            continue
        call = dict(zip(fields[8].split(":"), fields[column].split(":")))
        het = _parse_gt_is_het(call.get("GT", ""))
        try:
            pos = int(fields[1])
        except ValueError:
            continue
        if het is not None:
            yield fields[0], pos, het


def _sample_index(
    samples: list, vcf_path: Union[str, os.PathLike], sample: Optional[Union[str, int]]
) -> int:
    if not samples:
        raise ValueError(f"{vcf_path}: VCF has no sample columns; cannot infer genotypes.")
    if sample is None:
        if len(samples) > 1:
            warnings.warn(
                f"{vcf_path}: VCF contains {len(samples)} samples; "
                f"using the first one ({samples[0]!r}). "
                f"Pass sample=... to choose explicitly.",
                UserWarning,
                stacklevel=5,
            )
        return 0
    if isinstance(sample, int):
        if not (0 <= sample < len(samples)):
            raise IndexError(
                f"sample index {sample} out of range (file has {len(samples)} samples)"
            )
        return sample
    if sample not in samples:
        raise KeyError(f"sample {sample!r} not found in VCF (available: {samples})")
    return samples.index(sample)


def _parse_gt_is_het(gt: str) -> Optional[bool]:
    """Parse a VCF GT field. Returns None unless every allele is called."""
    # VCF 4.4 allows a phasing separator in front as well.
    alleles = gt.replace("|", "/").lstrip("/").split("/")
    if not all(allele.isdigit() for allele in alleles):
        return None
    return len(set(alleles)) > 1


def _read_bim(bim_path: Union[str, os.PathLike]) -> Iterator[Tuple[str, str]]:
    """Yield the chromosome and position of every variant, one per row of the .bed.

    A malformed row is an error: skipping it would pair every later variant
    with its neighbour's genotype.
    """
    with open(bim_path, "r") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 4 or not fields[3].lstrip("-").isdigit():
                raise ValueError(f"{bim_path}: line {number} is not a .bim row: {line.rstrip()!r}")
            yield fields[0], fields[3]


def _read_plink(prefix: Union[str, os.PathLike], sample: Union[str, int]) -> tuple:
    """The chromosomes, positions and heterozygosity of the sample's called variants."""
    base = Path(prefix)
    if base.suffix in {".bed", ".bim", ".fam"} and not Path(f"{base}.bed").exists():
        base = base.with_suffix("")
    bed, bim, fam = (Path(f"{base}{suffix}") for suffix in (".bed", ".bim", ".fam"))
    for p in (bed, bim, fam):
        if not p.exists():
            raise FileNotFoundError(p)

    with open(fam, "r") as f:
        fam_rows = [line.split() for line in f if line.strip()]
    n_samples = len(fam_rows)
    if isinstance(sample, int):
        if not (0 <= sample < n_samples):
            raise IndexError(f"sample index {sample} out of range; FAM has {n_samples} rows")
        sample_idx = sample
    else:
        matches = (i for i, row in enumerate(fam_rows) if len(row) >= 2 and sample in row[:2])
        sample_idx = next(matches, None)
        if sample_idx is None:
            raise KeyError(f"sample {sample!r} not found in {fam}")

    chroms: list = []
    positions: list = []
    for chrom, pos in _read_bim(bim):
        chroms.append(chrom)
        positions.append(int(pos))
    if not chroms:
        return [], [], []

    with open(bed, "rb") as f:
        magic = f.read(3)
    if magic[:2] != b"\x6c\x1b":
        raise ValueError(f"{bed}: not a PLINK .bed file (bad magic)")
    if magic[2:] != b"\x01":
        raise ValueError(f"{bed}: only variant-major .bed files are supported")
    bytes_per_variant = (n_samples + 3) // 4
    expected_size = 3 + bytes_per_variant * len(chroms)
    if bed.stat().st_size != expected_size:
        raise ValueError(
            f"{bed}: truncated, or does not match its .bim and .fam: {len(chroms)} variants and "
            f"{n_samples} samples need {expected_size} bytes, got {bed.stat().st_size}"
        )

    # A .bed can exceed the memory; mapping it reads only the pages with the sample's genotypes.
    column = np.memmap(bed, dtype=np.uint8, mode="r")[3 + sample_idx // 4 :: bytes_per_variant]
    # 00 hom A1, 01 missing, 10 het, 11 hom A2.
    genotypes = np.asarray(column >> 2 * (sample_idx % 4)) & 0b11
    called = genotypes != 0b01
    return (
        np.asarray(chroms, dtype=object)[called],
        np.asarray(positions, dtype=np.int64)[called],
        genotypes[called] == 0b10,
    )
