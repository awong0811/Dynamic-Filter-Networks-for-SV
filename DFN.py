import torch
import torch.nn as nn
import torch.nn.functional as F

from speechbrain.nnet.CNN import Conv1d as _Conv1d
# from speechbrain.nnet.linear import Linear
# from speechbrain.nnet.normalization import BatchNorm1d as _BatchNorm1d

# Skip transpose as much as possible for efficiency
class Conv1d(_Conv1d):
    """1D convolution. Skip transpose is used to improve efficiency."""

    def __init__(self, *args, **kwargs):
        super().__init__(skip_transpose=True, *args, **kwargs)

class DFN(nn.Module):
    def __init__(
        self,
        in_channels: int = 80, # 80 if passing in mel spec, 1 if passing in raw waveform
        hidden_channels: int = 80,
        squeeze_channels: int = None,
        out_channels: int = 1, # keep out_channels as 1 for spectrogram input
        kernel_size: int = 3,
        num_kernels: int = 1, # num_kernels = 1 for GFN, = # of mel bins for LFN
        activation=nn.ReLU,
    ):
        super().__init__()
        self.conv1 = Conv1d(
            in_channels=in_channels, out_channels=hidden_channels, kernel_size=5, stride=2
        )
        self.out_channels = out_channels
        self.squeeze_channels = squeeze_channels
        self.kernel_size = kernel_size
        self.num_kernels = num_kernels
        self.activation = activation()
        if squeeze_channels:
            self.squeeze = nn.Sequential(
                Conv1d(in_channels=hidden_channels, out_channels=squeeze_channels, kernel_size=1,),
                self.activation,
                Conv1d(in_channels=squeeze_channels, out_channels=hidden_channels, kernel_size=1,),
                self.activation,
            )
        self.conv2 = Conv1d(
            in_channels=hidden_channels, out_channels=out_channels*kernel_size**2*num_kernels, kernel_size=1,
        )
        self.conv_bias = Conv1d(
            in_channels=hidden_channels, out_channels=out_channels*num_kernels, kernel_size=1,
        )

    def forward(self, feats: torch.Tensor, wavs: torch.Tensor=None):
        def local_filtering(feat: torch.Tensor, kernels: torch.Tensor, bias: torch.Tensor, stride: int=1, padding: int=1):
            """
            feat: (batch_size=1, in_channels=1, H, W)
            kernels: (num_kernels, out_channels=1, in_channels=1, kernel_H, kernel_W)
            bias: (num_kernels)
            """
            # keep stride and padding both at 1 to keep filtered_spec the same size as feat
            filtered_spec = torch.zeros(feat.size()).to(device=feats.device)
            feat = F.pad(feat, pad=(padding,)*4)
            kernel_size = kernels.size(3)
            kernels = kernels.squeeze(1)

            # prepare for batched convolution
            # current implementation is slightly more optimized version of commented-out code
            # slices = torch.zeros(1, filtered_spec.size(2), kernel_size, feat.size(3)).to(device=feats.device)
            # for j in range(filtered_spec.size(2)//stride):
            #     slices[:,j:j+1,:,:] += feat[:,:,j*stride:j*stride+kernel_size,:]
            unfolded = feat.unfold(2, kernel_size, stride)  # shape: [1, 1, out_H, kernel_H, W]
            unfolded = unfolded.permute(0, 2, 3, 1, 4)       # [1, out_H, kernel_H, 1, W]
            slices = unfolded.reshape(1, unfolded.size(1), kernel_size, feat.size(3))

            filtered_spec = F.conv2d(slices, kernels, groups=80).transpose(1, 2)
            filtered_spec = filtered_spec + bias.reshape(1, 1, filtered_spec.size(2), 1)
            return filtered_spec

        feats = feats.transpose(1, 2)
        if wavs:
            wavs = wavs.transpose(1, 2)
        else:
            wavs = feats
        if self.num_kernels!= 1 and self.num_kernels != feats.size(1):
            raise ValueError(f"num_kernels {self.num_kernels} does not match feature channel dimension {feats.size(1)}")
        
        s = self.activation(self.conv1(wavs))
        if self.squeeze_channels:
            s = self.squeeze(s)
        s = s.mean(dim=2, keepdim=True)
        # bias: (batch_size, num_kernels*out_channels, 1)
        bias = self.conv_bias(s).squeeze()
        s = self.conv2(s)
        # tensor of kernels: (batch_size, num_kernels, out_channels, in_channels, kernel_height, kernel_width) 
        s = s.squeeze(dim=2).reshape(
            wavs.size(0), self.num_kernels, self.out_channels, 1, self.kernel_size, self.kernel_size
        )
        # treat mel spec as image with 1 channel (in_channels=out_channels=1)
        feats = feats.unsqueeze(1)
        out = []
        for i in range(feats.size(0)):
            # expand batch dim
            feat = feats[i].unsqueeze(0)
            # Global filtering
            if self.num_kernels == 1:
                # Apply convolution using F.conv2d
                # x: (batch_size, in_channels, height, width)
                # kernel: (out_channels, in_channels, kernel_height, kernel_width)
                kernel = s[i][0]
                b = bias[i].unsqueeze(0)
                filtered_spec = F.conv2d(feat, kernel, bias=b, stride=1, padding=1)
                out.append(filtered_spec)
            # Local filtering
            else:
                # Perform local filtering along each input channel
                # x: (batch, in_channels, height, width)
                # kernels: (num_kernels, out_channels, in_channels, kernel_height, kernel_width)
                kernels = s[i]
                b = bias[i]
                filtered_spec = local_filtering(feat, kernels, bias=b, stride=1, padding=1)
                out.append(filtered_spec)
        out = torch.stack(out, dim=0)
        out = out.squeeze().transpose(1, 2)
        return out

class GFN(DFN):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 80,
        squeeze_channels: int = None,
        out_channels: int = 1,
        kernel_size: int = 3,
        activation=nn.ReLU,
    ):
        super().__init__(
            in_channels = in_channels,
            hidden_channels = hidden_channels,
            squeeze_channels = squeeze_channels,
            out_channels = out_channels,
            kernel_size = kernel_size,
            num_kernels = 1, # num_kernels = 1 for GFN
            activation = activation,
        )

class LFN(DFN):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 80,
        squeeze_channels: int = None,
        out_channels: int = 1,
        kernel_size: int = 3,
        num_kernels = 80, # num_kernels = # of mel bins
        activation=nn.ReLU,
    ):
        super().__init__(
            in_channels = in_channels,
            hidden_channels = hidden_channels,
            squeeze_channels = squeeze_channels,
            out_channels = out_channels,
            kernel_size = kernel_size,
            num_kernels = num_kernels,
            activation = activation,
        )