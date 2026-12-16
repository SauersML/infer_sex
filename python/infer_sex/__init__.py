"""Infer genetic sex from variant data, with the rule and constants of the Rust crate `infer_sex`.

>>> from infer_sex import SexInferer, platform_from_bim
>>> inferer = SexInferer("hg38", platform_from_bim("cohort.bim", build="hg38"))
>>> inferer.infer_from_plink("cohort", sample=0).final_call
<InferredSex.MALE: 'male'>
"""

from ._api import *
from ._api import __all__

__version__ = "0.1.0"
