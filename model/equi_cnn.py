import torch
import torch.nn as nn
from typing import Optional

class EquiConv(nn.Module):
    """
        Equivariant Convolution Layer

        Args:
            in_channels     (int) : Number of input channels (features per time step).
            out_channels    (int) : Number of output channels after convolution.
            t_kernel_size   (int) : Size of the convolutional filter (TK).
            num_scales      (int) : Number of resolution levels.
            dilation_base (float) : Base factor for scale dilation.
            group          (bool) : Lifting / Time-Scale Group
            ts_kernel_size  (int) : Size of the time-scaled group convolutional filter (TSK).
    """

    def __init__(
        self,
        in_channels    : int,
        out_channels   : int,
        t_kernel_size  : int,
        num_scales     : int,
        dilation_base  : float,
        group          : bool,
        ts_kernel_size : Optional[int] = None
    ):

        super().__init__()

        self.in_channels    = in_channels
        self.out_channels   = out_channels
        self.t_kernel_size  = t_kernel_size
        self.num_scales     = num_scales
        self.dilation_base  = dilation_base
        self.group          = group
        self.ts_kernel_size = ts_kernel_size

        w = torch.empty(
            out_channels,
            in_channels,
            ts_kernel_size,
            t_kernel_size,
            dtype = torch.float32
        ) if group else torch.empty(
            out_channels, 
            in_channels, 
            t_kernel_size, 
            dtype = torch.float32
        )

        self.weight = nn.Parameter(nn.init.kaiming_uniform_(w))
        self.bias = nn.Parameter(
            nn.init.zeros_(
                torch.empty(
                    1, out_channels, 1, 1, 
                    dtype = torch.float32
                )
            )
        )

        self.scales = self.dilation_base ** torch.arange(num_scales)
        self.effected_kernel_size = 2 * ((self.t_kernel_size // 2) * self.scales).int() + self.t_kernel_size % 2

        if group:
            self.ind_p_psi = torch.arange(self.ts_kernel_size)      
            self.ind_p_f   = torch.arange(self.num_scales, dtype = torch.int32)
            self.phi       = (self.dilation_base - 1) * self.dilation_base ** (self.ind_p_f.view(self.num_scales, 1))

        self.b_splines = [
            self._compute_bspline(self.scales[i], emu)
                for i, emu in enumerate(self.effected_kernel_size)
        ]

        if group:
            self.ind = [
                torch.isin(self.ind_p_psi - self.ts_kernel_size // 2 + i, self.ind_p_f).nonzero(as_tuple = True)[0]
                    for i, emu in enumerate(self.effected_kernel_size)
            ]

    def _compute_bspline(
        self, 
        scale : int, 
        emu   : int
    ) -> torch.Tensor:
    
        """
            Precompute the scaled B-spline basis for a given scale.
        """
        
        tau = scale * (
            torch.arange(self.t_kernel_size).view(1, self.t_kernel_size) - self.t_kernel_size // 2
        )
        x = torch.arange(0, emu).view(emu, 1) - emu // 2
        pos = (x - tau) / scale # normalize x as standard Wavelet transform

        spline_vals = self.B_spline(pos) / scale
        mask = (pos.abs() <= 5).int()

        return spline_vals * mask

    def B_spline(
        self, 
        x: torch.Tensor
    ) -> torch.Tensor:

        """
            10th-order B-spline basis function (piecewise polynomial).
        """

        return (
            - 462 * (-0.5 + x) ** 10 * torch.sign(0.5 - x)
            + 330 * (-1.5 + x) ** 10 * torch.sign(1.5 - x)
            - 165 * (-2.5 + x) ** 10 * torch.sign(2.5 - x)
            + 55  * (-3.5 + x) ** 10 * torch.sign(3.5 - x)
            - 11  * (-4.5 + x) ** 10 * torch.sign(4.5 - x)
            +       (-5.5 + x) ** 10 * torch.sign(5.5 - x)
            - 462 * ( 0.5 + x) ** 10 * torch.sign(0.5 + x)
            + (165 * (3 + 2 * x) ** 10 * torch.sign(1.5 + x)) / 512
            - 165 * ( 2.5 + x) ** 10 * torch.sign(2.5 + x)
            + 55  * ( 3.5 + x) ** 10 * torch.sign(3.5 + x)
            - 11  * ( 4.5 + x) ** 10 * torch.sign(4.5 + x)
            + (5.5 + x) ** 10 * torch.sign(5.5 + x)
        ) / 7257600

    def forward(
        self, 
        x    : torch.Tensor 
    ) -> torch.Tensor:
        
        """
            Args:
                x: Input tensor of shape 
                    - Lifting : (batch, in_channels, seq_len)
                    - Group   : (batch, in_channels, num_scales, seq_len)

            Returns:
                Output tensor of shape (batch, out_channels, num_scales, seq_len)
        """

        if self.group:
            batch, in_channels, num_scales, seq_len = x.shape
            x = x * self.phi
        else:
            batch, in_channels, seq_len = x.shape

        out = torch.zeros(
            batch_size, 
            self.out_channels, 
            self.num_scales, 
            seq_len,
            dtype = torch.float32
        )

        for i in range(self.num_scales):
            
            w = self.weight[:,:,self.ind[i],:] if self.group else self.weight
            psi = torch.sum(
                w.unsqueeze(dim=2) * self.b_splines[i], # align with conv API
                dim=-1
            )

            out[:, :, i, :] = nn.functional.conv1d(
                input    = x[:,:,self.ind[i] - self.ts_kernel_size // 2 + i,:].view(batch, self.in_channels * len(self.ind[i]), seq_len) if self.group else x,
                weight   = psi.view(self.out_channels, self.in_channels * len(self.ind[i]), psi.shape[-1]) if self.group else psi,
                padding  = 'same',
                dilation = 1
            )

        return out + self.bias
