from nrem.models.ara import AsymmetricResidualAnchoring
from nrem.models.sre import SampleResidualEncoding
from nrem.modules.rea import ResidualEvidenceAggregator


def test_paper_named_modules_are_publicly_importable():
    assert SampleResidualEncoding.__name__ == "SampleResidualEncoding"
    assert AsymmetricResidualAnchoring.__name__ == "AsymmetricResidualAnchoring"
    assert ResidualEvidenceAggregator.__name__ == "ResidualEvidenceAggregator"
