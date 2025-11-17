import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
import torch.nn.functional as F
import numpy as np

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152', 'resnext50_32x4d', 'resnext101_32x8d',
           'wide_resnet50_2', 'wide_resnet101_2']


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
    'resnext50_32x4d': 'https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth',
    'resnext101_32x8d': 'https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth',
    'wide_resnet50_2': 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth',
    'wide_resnet101_2': 'https://download.pytorch.org/models/wide_resnet101_2-32ee1156.pth',
}


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """A bottleneck layer with optional shortcut and group convolution for efficient feature extraction."""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        """Initializes a standard bottleneck layer with optional shortcut and group convolution, supporting channel
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Processes input through two convolutions, optionally adds shortcut if channel dimensions match; input is a
        tensor.
        """
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class Conv(nn.Module):
    """Applies a convolution, batch normalization, and activation function to an input tensor in a neural network."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initializes a standard convolution layer with optional batch normalization and activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Applies a convolution followed by batch normalization and an activation function to the input tensor `x`."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Applies a fused convolution and activation function to the input tensor `x`."""
        return self.act(self.conv(x))


class ReflectedConvolution(nn.Module):
    
    def __init__(self, kernel_nums = 8, kernel_size = 3):
        super(ReflectedConvolution, self).__init__()
     
        self.kernel_nums = kernel_nums
        self.kernel_size = kernel_size  
        self.rg_bn = nn.BatchNorm2d(kernel_nums)
        self.gb_bn = nn.BatchNorm2d(kernel_nums)
        self.rb_bn = nn.BatchNorm2d(kernel_nums)
        self.filter = torch.nn.Parameter(torch.randn(self.kernel_nums, 1,  self.kernel_size,  self.kernel_size))
       # self.conv = nn.Conv2d(24, 24, 3, 1, 1, groups=1)
        
        self.init_weights()
  

      

    def init_weights(self):
        
        torch.nn.init.kaiming_normal_(self.filter)
        torch.nn.init.constant_(self.rg_bn.weight, 0.01)
        torch.nn.init.constant_(self.rg_bn.bias, 0)
        torch.nn.init.constant_(self.gb_bn.weight, 0.01)
        torch.nn.init.constant_(self.gb_bn.bias, 0)
        torch.nn.init.constant_(self.rb_bn.weight, 0.01)
        torch.nn.init.constant_(self.rb_bn.bias, 0)
        
    def mean_constraint(self, kernel):
        bs, cin, kw, kh =kernel.shape
        kernel_mean = torch.mean(kernel.view(bs, -1), dim=1, keepdim=True)
        kernel =  (kernel.view(bs, -1) - kernel_mean)
        return kernel.view(bs, cin, kw, kh)
    
    def forward(self, img):

        zeroMasks = torch.zeros_like(img)
        zeroMasks[img == 0] = 1
        log_img = torch.log(img + 1e-7)


        red_chan = log_img[:, 0, :, :].unsqueeze(1)
        green_chan = log_img[:, 1, :, :].unsqueeze(1)
        blue_chan = log_img[:, 2, :, :].unsqueeze(1)
        normalized_filter = self.mean_constraint(self.filter)

        # Red-Green
        filt_r1 = F.conv2d(red_chan, weight=normalized_filter, padding= self.kernel_size//2)
        filt_g1 = F.conv2d(green_chan, weight=-normalized_filter, padding= self.kernel_size//2)
        filt_rg = filt_r1 + filt_g1
        #filt_rg = torch.clamp(filt_rg, -1.0, 1.0)
        filt_rg = self.rg_bn(filt_rg)


        # Green-Blue
        filt_g2 = F.conv2d(green_chan, weight=normalized_filter, padding= self.kernel_size//2)
        filt_b1 = F.conv2d(blue_chan, weight=-normalized_filter, padding= self.kernel_size//2)
        filt_gb = filt_g2 + filt_b1
        #filt_gb = torch.clamp(filt_gb, -1.0, 1.0)
        filt_gb = self.gb_bn(filt_gb)


        # Red-Blue
        filt_r2 = F.conv2d(red_chan, weight=normalized_filter, padding= self.kernel_size//2)
        filt_b2 = F.conv2d(blue_chan, weight=-normalized_filter, padding= self.kernel_size//2)
        filt_rb = filt_r2 + filt_b2
       # filt_rb = torch.clamp(filt_rb, -1.0, 1.0)
        filt_rb = self.rb_bn(filt_rb)
  


        rg = filt_rg
        rg = torch.where(zeroMasks[:, 0:1, ...].expand(-1, self.kernel_nums, -1, -1)==1, 0, rg)
        gb = filt_gb
        gb = torch.where(zeroMasks[:, 1:2, ...].expand(-1, self.kernel_nums, -1, -1)==1, 0, gb)
        rb = filt_rb
        rb = torch.where(zeroMasks[:, 2:3, ...].expand(-1, self.kernel_nums, -1, -1)==1, 0, rb)
        
        
        out = torch.cat([rg, gb, rb], dim=1)
       
        return out


class IIBlock(nn.Module):
    #3, 24 , 32
    def __init__(self, kernel_nums=8, kernel_size=3, Gtheta = [0.6, 0.8]):
        self.Gtheta = Gtheta
        super(IIBlock, self).__init__()
        
        self.feat_projector = nn.Sequential(*[nn.Conv2d(3, 24, 3, 1, 1, groups=1), 
                                        nn.BatchNorm2d(24),
                                        nn.LeakyReLU(),
                                        ])
        self.fuse_net = nn.Sequential(*[nn.Conv2d(48, 32, 3, 1, 1, groups=2),
                                    nn.BatchNorm2d(32),
                                    nn.LeakyReLU(),
                                    nn.Conv2d(32, 3, 3, 1, 1, groups=1)])
        self.iim = ReflectedConvolution(kernel_nums, kernel_size)
    
    def forward(self, x):
        
        """
        Q: why Gamma for orignal image?
        A: Illumination Invariant Loss, please refer to our appendix.
        """
        x_gma = torch.pow(x, np.random.uniform(self.Gtheta[0], self.Gtheta[1]))
        x_gma = torch.clamp(x_gma, min=0, max=1)
        

        feat_ii, feat_ii_gma = list(map(self.iim, [x, x_gma]))
        feats = self.feat_projector(x)

        feats_ = torch.concat((feats, feat_ii), dim=1)
        x_out = self.fuse_net(feats_)
        

        return x_out, (feat_ii, feat_ii_gma)


class FSE(nn.Module):
    def __init__(self, c1 = 3, c2 = 32, k=6, s=2, p=None, g=1, d=1, act=True):
        
        super().__init__()
        self.iim = IIBlock(kernel_nums=8, kernel_size=5, Gtheta = [0.6, 0.8])
        self.conv = nn.Sequential(*[nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False), 
                                        nn.BatchNorm2d(c2),
                                        nn.SiLU(),
                                        ])
        self.conv_fuse = nn.Sequential(*[nn.Conv2d(c2 + 24, c2, 3, 1, 1, groups=2),
                                        nn.BatchNorm2d(c2),
                                        nn.SiLU(),
                                        ])

    def forward(self, x):
       
        return self.conv_fuse(torch.concate(self.conv(x), self.iim(x), dim=1))


class C3(nn.Module):
    """Implements a CSP Bottleneck module with three convolutions for enhanced feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes C3 module with options for channel count, bottleneck repetition, shortcut usage, group
        convolutions, and expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Performs forward propagation using concatenated outputs from two convolutions and a Bottleneck sequence."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SPPF(nn.Module):
    """Implements a fast Spatial Pyramid Pooling (SPPF) layer for efficient feature extraction in YOLOv5 models."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes YOLOv5 SPPF layer with given channels and kernel size for YOLOv5 model, combining convolution and
        max pooling.

        Equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Processes input through a series of convolutions and max pooling operations for feature extraction."""
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress torch 1.9.0 max_pool2d() warning
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Concat(nn.Module):
    """Concatenates tensors along a specified dimension for efficient tensor manipulation in neural networks."""

    def __init__(self, dimension=1):
        """Initializes a Concat module to concatenate tensors along a specified dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Concatenates a list of tensors along a specified dimension; `x` is a list of tensors, `dimension` is an
        int.
        """
        return torch.cat(x, self.d)


class Detect(nn.Module):
    """YOLOv5 Detect head for processing input tensors and generating detection outputs in object detection models."""

    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)

    def forward(self, x):
        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

            if not self.training:  # inference
                if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                    xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                    xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf), 4)
                z.append(y.view(bs, self.na * nx * ny, self.no))

        return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=check_version(torch.__version__, "1.10.0")):
        """Generates a mesh grid for anchor boxes with optional compatibility for torch versions < 1.10."""
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing="ij") if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5  # add grid offset, i.e. y = 2.0 * x - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid


class yolov5s(nn.Module):

    def __init__(self, num_classes=80):
        super(yolov5s, self).__init__()

        # 这里应该定义各个模块 建议最后定义
        self.fse = FSE(c1=3, c2=32, k=6, s=2, p=2)
        self.layer1 = nn.Sequential(*[Conv(c1=32, c2=64, k=3, s=2, p=1),
                                      C3(c1=64, c2=64,),])
        
        self.layer2 = nn.Sequential(*[Conv(c1=64, c2=128, k=3, s=2, p=1),
                                      C3(c1=128, c2=128,),
                                      C3(c1=128, c2=128,),])
        
        self.layer3 = nn.Sequential(*[Conv(c1=128, c2=256, k=3, s=2, p=1),
                                      C3(c1=256, c2=256,),
                                      C3(c1=256, c2=256,),
                                      C3(c1=256, c2=256,),])

        self.layer4 = nn.Sequential(*[Conv(c1=256, c2=512, k=3, s=2, p=1),
                                      C3(c1=512, c2=512,),])
        
        self.sppf = SPPF(c1=512, c2=512, k=5)

        self.layer5 = Conv(c1=512, c2=256, k=1, s=1, p=0)

        self.concat1 = Concat(dimension=1)
        self.layer6 = nn.Sequential(*[C3(c1=512, c2=256,),
                                      Conv(c1=256, c2=128, k=1, s=1, p=0),])
        
        self.concat2 = Concat(dimension=1)
        self.layer7 = C3(c1=256, c2=128)
        self.layer8 = Conv(c1=128, c2=128, k=3, s=2, p=1)
        self.concat3 = Concat(dimension=1)
        self.layer9 = C3(c1=256, c2=256)
        self.layer10 = Conv(c1=256, c2=256, k=3, s=2, p=1)
        self.concat4 = Concat(dimension=1)
        self.layer11 = C3(c1=512, c2=512)

        self.detect = Detect(nc=num_classes, 
                             anchors= [[[10,13, 16,30, 33,23], 
                                        [30,61, 62,45, 59,119], 
                                        [116,90, 156,198, 373,326]]],
                             ch=[128, 256, 512],)

        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d
        # self._norm_layer = norm_layer

        # self.inplanes = 64
        # self.dilation = 1
        # if replace_stride_with_dilation is None:
        #     # each element in the tuple indicates if we should replace
        #     # the 2x2 stride with a dilated convolution instead
        #     replace_stride_with_dilation = [False, False, False]
        # if len(replace_stride_with_dilation) != 3:
        #     raise ValueError("replace_stride_with_dilation should be None "
        #                      "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        # self.groups = groups
        # self.base_width = width_per_group

        # self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
        #                        bias=False)
        # self.bn1 = norm_layer(self.inplanes)
        # self.relu = nn.ReLU(inplace=True)
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # self.layer1 = self._make_layer(block, 64, layers[0])
        # self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
        #                                dilate=replace_stride_with_dilation[0])
        # self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
        #                                dilate=replace_stride_with_dilation[1])
        # self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
        #                                dilate=replace_stride_with_dilation[2])
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        # if zero_init_residual:
        #     for m in self.modules():
        #         if isinstance(m, Bottleneck):
        #             nn.init.constant_(m.bn3.weight, 0)
        #         elif isinstance(m, BasicBlock):
        #             nn.init.constant_(m.bn2.weight, 0)
        
        # self.proj_head = proj_head(512 * block.expansion)

    # def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
    #     norm_layer = self._norm_layer
    #     downsample = None
    #     previous_dilation = self.dilation
    #     if dilate:
    #         self.dilation *= stride
    #         stride = 1
    #     if stride != 1 or self.inplanes != planes * block.expansion:
    #         downsample = nn.Sequential(
    #             conv1x1(self.inplanes, planes * block.expansion, stride),
    #             norm_layer(planes * block.expansion),
    #         )

    #     layers = []
    #     layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
    #                         self.base_width, previous_dilation, norm_layer))
    #     self.inplanes = planes * block.expansion
    #     for _ in range(1, blocks):
    #         layers.append(block(self.inplanes, planes, groups=self.groups,
    #                             base_width=self.base_width, dilation=self.dilation,
    #                             norm_layer=norm_layer))

    #     return nn.Sequential(*layers)

    def _forward_impl(self, x, proj):

        x = self.fse(x)
        x = self.layer1(x)
        x = self.layer2(x)
        P3_s = x
        x = self.layer3(x)
        p4_s = x
        x = self.layer4(x)
        x = self.sppf(x)
        p5_s = x
        x = self.layer5(x)
        p5_m = x
        x = nn.Upsample(scale_factor=2, mode='nearest')(x)
        x = self.concat1([x, p4_s])
        x = self.layer6(x)
        p4_m = x
        x = nn.Upsample(scale_factor=2, mode='nearest')(x)
        x = self.concat2([x, P3_s])
        p3_m = x
        x = self.layer7(x)
        p3_l = x
        x = self.layer8(x)
        x = self.concat3([x, p4_m])
        x = self.layer9(x)
        p4_l = x
        x = self.layer10(x)
        x = self.concat4([x, p5_m])
        x = self.layer11(x)
        p5_l = x
        


        # x = self.conv(x,64, 6, 2, 2)
        # # layer1
        # x = self.conv(x,128,3,2,1)
        # x = self.c3(x,128)
        # # layer2
        # x = self.conv(x,256,3,2,1)
        # x = self.c3(x,2,256)
        # P3_s = x
        # # layer3
        # x = self.conv(x,512,3,2,1)
        # x = self.c3(x,3,512)
        # p4_s = x
        # # layer4
        # x = self.conv(x,1024,3,2,1)
        # x = self.c3(x,1,1024)
        # # sppf
        # x = self.sppf(x,1024,5)
        # p5_s = x
        # # layer5
        # x = self.conv(x,512,1,1,0)
        # p5_m = x

        # x = nn.Upsample(scale_factor=2, mode='nearest')(x)
        # # concat1
        # x = self.concat([x, p4_s])
        # # layer6
        # x = self.c3(x,1,512)
        # x = self.conv(x,256,1,1,0)
        # p4_m = x

        # x = nn.Upsample(scale_factor=2, mode='nearest')(x)
        # # concat2
        # x = self.concat([x, P3_s])
        # p3_m = x
        # # layer7
        # x = self.c3(x,1,256)
        # p3_l = x
        # # layer8
        # x = self.conv(x,256,3,2,1)
        # # concat3
        # x = self.concat([x, p4_m])
        # # layer9
        # x = self.c3(x,1,512)
        # p4_l = x
        # # layer10
        # x = self.conv(x,512,3,2,1)
        # # concat4
        # x = self.concat([x, p5_m])
        # # layer11
        # x = self.c3(x,1,1024)
        # p5_l = x

        # 特征金字塔 P3_l, P4_l, P5_l
        pyrmid_feats = [p3_l, p4_l, p5_l]

        f = self.detect(pyrmid_feats)

        if proj:
            return f, pyrmid_feats
        else:
            return f

    def forward(self, x, proj=False):
        return self._forward_impl(x, proj=proj)

class proj_head(nn.Module):
    def __init__(self, ch):
        super(proj_head, self).__init__()
        self.in_features = ch

        self.fc1 = nn.Linear(ch, ch)
        self.bn1 = nn.BatchNorm1d(ch)
        self.fc2 = nn.Linear(ch, ch, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x,):
        # debug
        # print("adv attack: {}".format(flag_adv))

        x = self.fc1(x)
        x = self.bn1(x)

        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)

        return x


def yolo(pretrained=False, progress=True, **kwargs):
    model = yolov5s()
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model
