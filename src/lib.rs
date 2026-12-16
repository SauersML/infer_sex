//! A high-performance, zero-dependency Rust library for inferring genetic sex
//! from summarized variant data.
//!
//! The algorithm consumes an iterator of [`VariantInfo`] structs in a single
//! pass, counting valid and heterozygous observations across autosomes and sex
//! chromosomes. Metrics are normalized by platform-level "attempted" locus
//! counts that the caller must provide via [`PlatformDefinition`], making the
//! library resilient to platform density and sample quality differences.
//!
//! # Example
//!
//! ```
//! use infer_sex::{
//!     Chromosome, GenomeBuild, InferenceConfig, InferredSex, PlatformDefinition,
//!     SexInferenceAccumulator, VariantInfo,
//! };
//!
//! let config = InferenceConfig {
//!     build: GenomeBuild::Build38,
//!     platform: PlatformDefinition {
//!         n_attempted_autosomes: 2_000,
//!         n_attempted_y_nonpar: 1_000,
//!     },
//! };
//!
//! // Every fourth call is heterozygous, on the autosomes and on X, and none of the Y was read.
//! let mut acc = SexInferenceAccumulator::new(config);
//! for i in 0..2_000 {
//!     let is_heterozygous = i % 4 == 0;
//!     let pos = 10_000_000 + 50_000 * i;
//!     acc.process_variant(&VariantInfo { chrom: Chromosome::Autosome, pos, is_heterozygous });
//!     acc.process_variant(&VariantInfo { chrom: Chromosome::X, pos, is_heterozygous });
//! }
//!
//! let result = acc.finish().expect("valid platform counts");
//! assert_eq!(result.final_call, InferredSex::Female);
//! println!("Report: {:?}", result.report);
//! ```
//!
//! # The call
//!
//! Two questions are answered separately, each by a rate relative to the sample's own autosomes:
//!
//! * How many X chromosomes? One X is never heterozygous, apart from errors.
//! * Is there a Y chromosome? Without one, its loci are mostly not called.
//!
//! The rate has to be on one side of a gap, and the other answer has to make it improbable: less
//! than 1 in 1,000 for the number of loci read. A Y or one X is male, two X are female. The call is
//! `InferredSex::Indeterminate` when neither question has an answer, and when the answers contradict
//! each other, as with one X and no Y, two X and a Y, or a mixture of two people. A missing Y alone
//! is no call either: some men have lost the Y in the sampled tissue.
//!
//! ## Platform definitions (`n_attempted_*`)
//!
//! The attempted locus counts must match the exact loci that will be streamed into
//! [`SexInferenceAccumulator::process_variant`]. A common pattern is to pre-scan a BIM (or similar)
//! file, counting the sites on chromosomes 1 to 22 and the Y sites for which
//! [`GenomeBuild::is_in_y_non_par`] holds.
//!
//! The variant stream passed to [`SexInferenceAccumulator`] must be derived from the
//! same locus set; down-sampling autosomes for speed requires that
//! `n_attempted_autosomes` reflect the down-sampled set.

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenomeBuild {
    Build37,
    Build38,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlgorithmConstants {
    pub par1_x: (u64, u64),
    pub non_par_x: (u64, u64),
    pub par2_x: (u64, u64),
    pub par1_y: (u64, u64),
    pub non_par_y: (u64, u64),
    pub par2_y: (u64, u64),
    pub epsilon: f64,
}

impl AlgorithmConstants {
    pub fn from_build(build: GenomeBuild) -> Self {
        match build {
            GenomeBuild::Build37 => Self {
                par1_x: (60_001, 2_699_520),
                non_par_x: (2_699_521, 154_931_043),
                par2_x: (154_931_044, 155_260_560),
                par1_y: (10_001, 2_649_520),
                non_par_y: (2_649_521, 59_034_049),
                par2_y: (59_034_050, 59_363_566),
                epsilon: 1e-9,
            },
            GenomeBuild::Build38 => Self {
                par1_x: (10_001, 2_781_479),
                non_par_x: (2_781_480, 155_701_382),
                par2_x: (155_701_383, 156_030_895),
                par1_y: (10_001, 2_781_479),
                non_par_y: (2_781_480, 56_887_902),
                par2_y: (56_887_903, 57_217_415),
                epsilon: 1e-9,
            },
        }
    }

    pub fn is_in_x_par(&self, pos: u64) -> bool {
        (pos >= self.par1_x.0 && pos <= self.par1_x.1)
            || (pos >= self.par2_x.0 && pos <= self.par2_x.1)
    }

    pub fn is_in_x_non_par(&self, pos: u64) -> bool {
        pos >= self.non_par_x.0 && pos <= self.non_par_x.1
    }

    pub fn is_in_y_par(&self, pos: u64) -> bool {
        (pos >= self.par1_y.0 && pos <= self.par1_y.1)
            || (pos >= self.par2_y.0 && pos <= self.par2_y.1)
    }

    pub fn is_in_y_non_par(&self, pos: u64) -> bool {
        pos >= self.non_par_y.0 && pos <= self.non_par_y.1
    }
}

impl GenomeBuild {
    pub fn algorithm_constants(&self) -> AlgorithmConstants {
        AlgorithmConstants::from_build(*self)
    }

    pub fn is_in_x_par(&self, pos: u64) -> bool {
        self.algorithm_constants().is_in_x_par(pos)
    }

    pub fn is_in_x_non_par(&self, pos: u64) -> bool {
        self.algorithm_constants().is_in_x_non_par(pos)
    }

    pub fn is_in_y_par(&self, pos: u64) -> bool {
        self.algorithm_constants().is_in_y_par(pos)
    }

    pub fn is_in_y_non_par(&self, pos: u64) -> bool {
        self.algorithm_constants().is_in_y_non_par(pos)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformDefinition {
    /// Total attempted autosomal loci for this dataset/platform.
    pub n_attempted_autosomes: u64,
    /// Total attempted Y non-PAR loci for this dataset/platform.
    pub n_attempted_y_nonpar: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceConfig {
    pub build: GenomeBuild,
    pub platform: PlatformDefinition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chromosome {
    Autosome,
    X,
    Y,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantInfo {
    /// Chromosome the variant belongs to.
    pub chrom: Chromosome,
    /// 1-based position of the variant.
    pub pos: u64,
    /// Whether the genotype is heterozygous. Missing calls must not be emitted.
    pub is_heterozygous: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferredSex {
    Male,
    Female,
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct EvidenceReport {
    /// Y genome density metric.
    pub y_genome_density: Option<f64>,
    /// X-to-autosome heterozygosity ratio.
    pub x_autosome_het_ratio: Option<f64>,
    /// Composite index combining Y density and X normalization.
    pub composite_sex_index: Option<f64>,
    /// 1 or 2, or `None` when the X calls do not tell.
    pub x_copies: Option<u8>,
    /// Whether a Y chromosome was read, or `None` when the Y calls do not tell.
    pub has_y: Option<bool>,

    // Raw counts for QC/debugging.
    pub auto_valid_count: u64,
    pub auto_het_count: u64,
    pub x_non_par_valid_count: u64,
    pub x_non_par_het_count: u64,
    pub x_par_valid_count: u64,
    pub x_par_het_count: u64,
    pub y_non_par_valid_count: u64,
    pub y_par_valid_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InferenceResult {
    pub final_call: InferredSex,
    pub report: EvidenceReport,
}

#[derive(Debug, Clone, PartialEq)]
pub enum InferenceError {
    /// Platform definition provided zero attempted loci for required regions.
    InvalidPlatformCounts(&'static str),
    /// Observed counts exceeded platform attempted counts, indicating mismatched inputs.
    ObservedExceedsAttempted(&'static str),
}

#[derive(Debug)]
pub struct SexInferenceAccumulator {
    config: InferenceConfig,
    constants: AlgorithmConstants,
    report: EvidenceReport,
    x_windows: HashSet<u64>,
}

impl SexInferenceAccumulator {
    pub fn new(config: InferenceConfig) -> Self {
        Self {
            constants: AlgorithmConstants::from_build(config.build),
            config,
            report: EvidenceReport::default(),
            x_windows: HashSet::new(),
        }
    }

    pub fn process_variant(&mut self, variant: &VariantInfo) {
        let report = &mut self.report;
        let het = u64::from(variant.is_heterozygous);
        match variant.chrom {
            Chromosome::Autosome => {
                report.auto_valid_count += 1;
                report.auto_het_count += het;
            }
            Chromosome::X => {
                if self.constants.is_in_x_par(variant.pos) {
                    report.x_par_valid_count += 1;
                    report.x_par_het_count += het;
                } else if self.constants.is_in_x_non_par(variant.pos) {
                    report.x_non_par_valid_count += 1;
                    report.x_non_par_het_count += het;
                    self.x_windows.insert(variant.pos / X_WINDOW);
                }
            }
            Chromosome::Y => {
                if self.constants.is_in_y_par(variant.pos) {
                    report.y_par_valid_count += 1;
                } else if self.constants.is_in_y_non_par(variant.pos) {
                    report.y_non_par_valid_count += 1;
                }
            }
        }
    }

    pub fn finish(self) -> Result<InferenceResult, InferenceError> {
        let platform = self.config.platform;
        let epsilon = self.constants.epsilon;
        let mut report = self.report;

        if platform.n_attempted_autosomes == 0 {
            return Err(InferenceError::InvalidPlatformCounts(
                "n_attempted_autosomes must be > 0",
            ));
        }
        if report.auto_valid_count > platform.n_attempted_autosomes {
            return Err(InferenceError::ObservedExceedsAttempted(
                "observed autosomal variants exceed platform definition",
            ));
        }
        if report.y_non_par_valid_count > platform.n_attempted_y_nonpar {
            return Err(InferenceError::ObservedExceedsAttempted(
                "observed Y non-PAR variants exceed platform definition",
            ));
        }

        let total_sex_observed = report.x_non_par_valid_count
            + report.x_par_valid_count
            + report.y_non_par_valid_count
            + report.y_par_valid_count;
        if total_sex_observed == 0 {
            return Ok(InferenceResult {
                final_call: InferredSex::Indeterminate,
                report,
            });
        }

        let auto_valid = report.auto_valid_count as f64 + epsilon;
        if report.auto_valid_count > 0 && platform.n_attempted_y_nonpar > 0 {
            let auto_rate = auto_valid / platform.n_attempted_autosomes as f64;
            let y_rate = report.y_non_par_valid_count as f64 / platform.n_attempted_y_nonpar as f64;
            report.y_genome_density = Some(y_rate / auto_rate);
        }
        if report.auto_valid_count > 0 && report.x_non_par_valid_count > 0 {
            let auto_het_rate = report.auto_het_count as f64 / auto_valid;
            let x_het_rate =
                report.x_non_par_het_count as f64 / (report.x_non_par_valid_count as f64 + epsilon);
            report.x_autosome_het_ratio = Some(x_het_rate / (auto_het_rate + epsilon));
        }
        report.composite_sex_index = report
            .y_genome_density
            .zip(report.x_autosome_het_ratio)
            .map(|(y, x)| y / (x + epsilon));

        let rate = |count: u64, total: u64| (total > 0).then(|| count as f64 / total as f64);
        let x_loci = report.x_non_par_valid_count as f64;
        let x_windows = self.x_windows.len() as f64;
        report.x_copies = rate(report.x_non_par_het_count, report.x_non_par_valid_count)
            .zip(rate(report.auto_het_count, report.auto_valid_count))
            .filter(|_| report.auto_het_count >= MIN_AUTOSOMAL_HETS)
            .and_then(|(observed, autosomal)| {
                // More heterozygous calls than windows, seen or expected, are one for each window.
                let trials = |rate: f64| x_loci.min(x_windows / rate.max(observed));
                side_of_gap(observed, autosomal, X_HET_RATIO_GAP, trials)
            })
            .map(|two| 1 + u8::from(two));
        let y_loci = platform.n_attempted_y_nonpar;
        report.has_y = rate(report.y_non_par_valid_count, y_loci)
            .zip(rate(report.auto_valid_count, platform.n_attempted_autosomes))
            // A Y without a missing call may be a list of only those loci that were called.
            .filter(|&(observed, autosomal)| observed < 1.0 && autosomal > 0.0)
            .and_then(|(observed, autosomal)| {
                side_of_gap(observed, autosomal, Y_DENSITY_GAP, |_| y_loci as f64)
            });

        let final_call = match (report.x_copies, report.has_y) {
            (Some(1) | None, Some(true)) | (Some(1), None) => InferredSex::Male,
            // A missing Y alone does not make a woman: some men have lost it in the sampled tissue.
            (Some(2), Some(false) | None) => InferredSex::Female,
            _ => InferredSex::Indeterminate,
        };
        Ok(InferenceResult { final_call, report })
    }
}

/// Neighbouring X variants are inherited together, so a woman is often heterozygous at all of them
/// or at none. A window of this many base pairs counts as one heterozygous call at most.
const X_WINDOW: u64 = 250_000;

/// X heterozygosity relative to the autosomes: below the first with one X, above the second with
/// two. On the Omni 2.5 and Affymetrix 6.0 arrays of the 1000 Genomes Project, 99.7% of men are
/// below 0.09 and 99% of women above 0.5.
const X_HET_RATIO_GAP: (f64, f64) = (0.2, 0.35);

/// Y call rate relative to the autosomes: below the first without a Y, above the second with one.
/// On the same arrays all women are at 0.28 or below and 99% of men above 0.67.
const Y_DENSITY_GAP: (f64, f64) = (0.3, 0.6);

/// Fewer heterozygous autosomal calls than this do not measure heterozygosity.
const MIN_AUTOSOMAL_HETS: u64 = 10;

/// Which side of `gap` the `observed` rate is on: `Some(false)` below it, `Some(true)` above it, and
/// `None` inside it or when the far side is not improbable enough. The gap is relative to the
/// `autosomal` rate, and `trials` is how many independent trials a true rate would have had.
fn side_of_gap(
    observed: f64,
    autosomal: f64,
    gap: (f64, f64),
    trials: impl Fn(f64) -> f64,
) -> Option<bool> {
    // The Chernoff bound on the tail of the binomial, which holds for any number of trials.
    let excludes = |other: f64| {
        let term = |p: f64, q: f64| if p > 0.0 { p * (p / q).ln() } else { 0.0 };
        let divergence = term(observed, other) + term(1.0 - observed, 1.0 - other);
        trials(other) * divergence >= 1_000_f64.ln()
    };
    let (low, high) = (gap.0 * autosomal, gap.1 * autosomal);
    if observed < low && excludes(high) {
        Some(false)
    } else if observed > high && excludes(low) {
        Some(true)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use std::fs::File;
    use std::io::{BufRead, BufReader};

    const AUTOSOME: u64 = 1_000_000;
    const X: u64 = 10_000_000;
    const Y: u64 = 5_000_000;

    fn accumulator(
        n_attempted_autosomes: u64,
        n_attempted_y_nonpar: u64,
    ) -> SexInferenceAccumulator {
        SexInferenceAccumulator::new(InferenceConfig {
            build: GenomeBuild::Build38,
            platform: PlatformDefinition {
                n_attempted_autosomes,
                n_attempted_y_nonpar,
            },
        })
    }

    /// Adds `n` variants along the chromosome; every `het_every`th one is heterozygous, none if it is 0.
    fn feed(
        acc: &mut SexInferenceAccumulator,
        chrom: Chromosome,
        start: u64,
        n: u64,
        het_every: u64,
    ) {
        for i in 0..n {
            acc.process_variant(&VariantInfo {
                chrom,
                pos: start + 100_000 * i,
                is_heterozygous: het_every > 0 && i % het_every == 0,
            });
        }
    }

    #[test]
    fn female_sample_shows_high_x_het_ratio_and_low_y_density() {
        let mut acc = accumulator(2_000, 1_000);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_500, 2);
        feed(&mut acc, Chromosome::X, X, 400, 1);
        feed(&mut acc, Chromosome::Y, Y, 2, 0);

        let InferenceResult { final_call, report } = acc.finish().unwrap();
        assert_eq!(final_call, InferredSex::Female);
        assert!(report.y_genome_density.unwrap() < 0.1);
        assert!(report.x_autosome_het_ratio.unwrap() > 0.5);
        assert!(report.composite_sex_index.unwrap() < 0.5);
    }

    #[test]
    fn male_sample_shows_high_y_density_and_low_x_het_ratio() {
        let mut acc = accumulator(2_000, 1_000);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000, 3);
        feed(&mut acc, Chromosome::X, X, 400, 0);
        feed(&mut acc, Chromosome::Y, Y, 400, 0);

        let InferenceResult { final_call, report } = acc.finish().unwrap();
        assert_eq!(final_call, InferredSex::Male);
        assert!(report.y_genome_density.unwrap() > 0.5);
        assert!(report.x_autosome_het_ratio.unwrap() < 0.2);
        assert!(report.composite_sex_index.unwrap() > 1.0);
    }

    #[test]
    fn par_variants_do_not_influence_non_par_metrics() {
        let constants = GenomeBuild::Build38.algorithm_constants();
        let mut acc = accumulator(2_000, 1_000);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 100, 0);
        feed(&mut acc, Chromosome::X, constants.par1_x.0 + 10, 1, 1);
        feed(&mut acc, Chromosome::X, constants.par2_x.0 + 10, 1, 1);
        feed(&mut acc, Chromosome::Y, constants.par1_y.0 + 10, 1, 0);
        feed(&mut acc, Chromosome::Y, constants.par2_y.0 + 10, 1, 0);

        let report = acc.finish().unwrap().report;
        assert_eq!(report.x_non_par_valid_count, 0);
        assert_eq!(report.x_non_par_het_count, 0);
        assert_eq!(report.y_non_par_valid_count, 0);
    }

    #[test]
    fn metrics_are_platform_invariant_when_counts_scale() {
        let [small, large] = [1, 2].map(|scale| {
            let mut acc = accumulator(2_000 * scale, 500 * scale);
            feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000 * scale, 5);
            feed(&mut acc, Chromosome::X, X, 400 * scale, 10);
            feed(&mut acc, Chromosome::Y, Y, 200 * scale, 0);
            acc.finish().unwrap().report
        });

        let y = [&small, &large].map(|report| report.y_genome_density.unwrap());
        assert!((y[0] - y[1]).abs() < 1e-9);
        let x = [&small, &large].map(|report| report.x_autosome_het_ratio.unwrap());
        assert!((x[0] - x[1]).abs() < 1e-9);
    }

    #[test]
    fn without_y_loci_x_decides() {
        for (het_every, call) in [(1, InferredSex::Female), (0, InferredSex::Male)] {
            let mut acc = accumulator(1_000, 0);
            feed(&mut acc, Chromosome::Autosome, AUTOSOME, 500, 2);
            feed(&mut acc, Chromosome::X, X, 200, het_every);

            let InferenceResult { final_call, report } = acc.finish().unwrap();
            assert_eq!(report.y_genome_density, None);
            assert_eq!(final_call, call);
        }
    }

    #[test]
    fn a_handful_of_loci_is_not_a_call() {
        for (het_every, y_calls) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut acc = accumulator(1_000, 2);
            feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000, 3);
            feed(&mut acc, Chromosome::X, X, 5, het_every);
            feed(&mut acc, Chromosome::Y, Y, y_calls, 0);
            assert_eq!(acc.finish().unwrap().final_call, InferredSex::Indeterminate);
        }
    }

    #[test]
    fn neighbouring_loci_are_one_observation() {
        for is_heterozygous in [false, true] {
            let mut acc = accumulator(1_000, 0);
            feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000, 3);
            for pos in X..X + 500 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::X,
                    pos,
                    is_heterozygous,
                });
            }
            assert_eq!(acc.finish().unwrap().final_call, InferredSex::Indeterminate);
        }
    }

    #[test]
    fn x_and_y_that_contradict_each_other_are_not_a_call() {
        for (het_every, y_calls, x_copies, has_y) in [(0, 2, 1, false), (3, 95, 2, true)] {
            let mut acc = accumulator(1_000, 100);
            feed(&mut acc, Chromosome::Autosome, AUTOSOME, 990, 3);
            feed(&mut acc, Chromosome::X, X, 500, het_every);
            feed(&mut acc, Chromosome::Y, Y, y_calls, 0);

            let InferenceResult { final_call, report } = acc.finish().unwrap();
            assert_eq!((report.x_copies, report.has_y), (Some(x_copies), Some(has_y)));
            assert_eq!(final_call, InferredSex::Indeterminate);
        }
    }

    #[test]
    fn a_missing_y_alone_is_not_a_woman() {
        let mut acc = accumulator(1_000, 100);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 990, 3);
        feed(&mut acc, Chromosome::X, X, 5, 0);
        feed(&mut acc, Chromosome::Y, Y, 2, 0);

        let InferenceResult { final_call, report } = acc.finish().unwrap();
        assert_eq!((report.x_copies, report.has_y), (None, Some(false)));
        assert_eq!(final_call, InferredSex::Indeterminate);
    }

    #[test]
    fn stray_y_calls_in_a_list_of_variants_do_not_make_a_woman_a_man() {
        let mut acc = accumulator(1_000, 40);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000, 2);
        feed(&mut acc, Chromosome::X, X, 500, 2);
        feed(&mut acc, Chromosome::Y, Y, 40, 0);

        let InferenceResult { final_call, report } = acc.finish().unwrap();
        assert_eq!((report.x_copies, report.has_y), (Some(2), None));
        assert_eq!(final_call, InferredSex::Female);
    }

    #[test]
    fn autosome_only_samples_return_indeterminate() {
        let mut acc = accumulator(2_000, 1_000);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 1_000, 2);

        let InferenceResult { final_call, report } = acc.finish().unwrap();
        assert_eq!(final_call, InferredSex::Indeterminate);
        assert!(report.y_genome_density.is_none());
        assert!(report.x_autosome_het_ratio.is_none());
        assert!(report.composite_sex_index.is_none());
    }

    #[test]
    fn errors_when_platform_counts_are_zero_or_mismatched() {
        assert!(matches!(
            accumulator(0, 10).finish(),
            Err(InferenceError::InvalidPlatformCounts(_))
        ));

        let mut acc = accumulator(2_000, 1_000);
        feed(&mut acc, Chromosome::Autosome, AUTOSOME, 2_100, 0);
        assert!(matches!(
            acc.finish(),
            Err(InferenceError::ObservedExceedsAttempted(_))
        ));
    }

    /// Chromosome, position and genotype of every site of a 23andMe file.
    fn dtc_rows(path: &str) -> Vec<(Chromosome, u64, String)> {
        let reader = BufReader::new(GzDecoder::new(File::open(path).unwrap()));
        let mut rows = Vec::new();
        for line in reader.lines() {
            let line = line.unwrap();
            let fields: Vec<&str> = line.trim().split('\t').collect();
            let [_, chrom, pos, genotype] = fields[..] else {
                continue;
            };
            let Ok(pos) = pos.parse() else {
                continue;
            };
            let chrom = match chrom {
                "X" => Chromosome::X,
                "Y" => Chromosome::Y,
                "MT" => continue,
                _ => Chromosome::Autosome,
            };
            rows.push((chrom, pos, genotype.to_string()));
        }
        rows
    }

    #[test]
    fn dtc_sample_infers_male() {
        let path = format!(
            "{}/data/genome_Christopher_Smith_v5_Full_20230926164611_test.txt.gz",
            env!("CARGO_MANIFEST_DIR")
        );
        let rows = dtc_rows(&path);
        let build = GenomeBuild::Build37;
        let autosomal = rows
            .iter()
            .filter(|(chrom, ..)| *chrom == Chromosome::Autosome);
        let y_non_par = rows
            .iter()
            .filter(|(chrom, pos, _)| *chrom == Chromosome::Y && build.is_in_y_non_par(*pos));
        let platform = PlatformDefinition {
            n_attempted_autosomes: autosomal.count() as u64,
            n_attempted_y_nonpar: y_non_par.count() as u64,
        };
        assert!(platform.n_attempted_autosomes > 0);
        assert!(platform.n_attempted_y_nonpar > 0);

        let mut acc = SexInferenceAccumulator::new(InferenceConfig {
            build,
            platform,
        });
        for (chrom, pos, genotype) in rows
            .iter()
            .filter(|(_, _, genotype)| !genotype.contains('-'))
        {
            let bases = genotype.as_bytes();
            acc.process_variant(&VariantInfo {
                chrom: *chrom,
                pos: *pos,
                is_heterozygous: bases.len() == 2 && bases[0] != bases[1],
            });
        }
        assert_eq!(acc.finish().unwrap().final_call, InferredSex::Male);
    }
}
