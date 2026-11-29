import torch

from btgate.models.members import build_member


def test_members_output_four_classes():
    for name in ["resnet101", "densenet169"]:
        net = build_member(name, pretrained=False).eval()
        with torch.no_grad():
            out = net(torch.randn(2, 3, 224, 224))
        assert out.shape == (2, 4), name
