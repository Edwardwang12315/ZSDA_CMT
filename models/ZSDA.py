from wsgiref import headers
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import inspect
from models.yolo import Model


def batchnorm(in_planes):
    "batch norm 2d"
    return nn.BatchNorm2d(in_planes, affine=True, eps=1e-5, momentum=0.1)


def conv3x3(in_planes, out_planes, stride=1, bias=False):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=bias)


def conv1x1(in_planes, out_planes, stride=1, bias=False):
    "1x1 convolution"
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


def convbnrelu(in_planes, out_planes, kernel_size, stride=1, groups=1, act=True):
    "conv-batchnorm-relu"
    if act:
        return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size, stride=stride, padding=int(kernel_size / 2.), groups=groups, bias=False),
                             batchnorm(out_planes),
                             nn.ReLU6(inplace=True))
    else:
        return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size, stride=stride, padding=int(kernel_size / 2.), groups=groups, bias=False),
                             batchnorm(out_planes))


class Yolo_BYOL(nn.Module):

    def __init__(self, model_st, model_tc, anchors=None, m=0.99):
        # TODO fix bn_running_stats
        self.m = m
        super().__init__()

        # print(f'anchor is {anchors}')
        # exit()
        self.yolo = model_st
        self.encoder_k = model_tc

        # ⭐ 关键：暴露出与 YOLOv5-DetectionModel 相同的接口
        # 会导致冗余注册
        # self.model = self.yolo.model        # ModuleList
        # self.stride = self.yolo.stride          # torch.tensor([8., 16., 32.])

        self.nc = getattr(self.yolo, 'nc', None)
        self.names = getattr(self.yolo, 'names', None)

        # 原方法中的编码器q和k不能继续用
        # 按 bbox 抽取特征 再进行空间与类别预测
        # 这是后话 先按照q和k的设计 调整好通道参数

        self.head_q = proj_det(in_channels=model_st.model[-1].inch, anchors=anchors)
        self.head_k = proj_det(in_channels=model_st.model[-1].inch, anchors=anchors)
        self.pred = pred_det(in_channels=self.head_q.outch, anchors=anchors) # 作者强调了该 “预测器” 非常重要

        for param_k in self.encoder_k.parameters():
            param_k.requires_grad = False  # not update by gradient
        for param_k in self.head_k.parameters():
            param_k.requires_grad = False  # not update by gradient

        try:
            for param_q, param_k in zip(self.yolo.parameters(), self.encoder_k.parameters()):
                param_k.data.copy_(param_q.data)  # initialize
        except:
            for param_q, param_k in zip(self.yolo.module.parameters(), self.encoder_k.parameters()):
                param_k.data.copy_(param_q.data)  # initialize
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data.copy_(param_q.data)  # initialize

    @property
    def model(self):
        # 这里只是“借用”一下 yolo.model，不把它注册为新的子模块
        return self.yolo.model

    @property
    def stride(self):
        # stride 也可以这样转发，保证和 yolo 始终一致
        return self.yolo.stride
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        Momentum update of the key encoder
        """
        try:
            for param_q, param_k in zip(self.yolo.parameters(), self.encoder_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        except:
            for param_q, param_k in zip(self.yolo.module.parameters(), self.encoder_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    def _momentum_update_key_head(self):
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    def forward(self, day, night=None, dual=False, train_head=False, update=True, similarity=False, proj=False):
        
        if proj: # 基本到不了这里
            print(f'{__file__}:{inspect.currentframe().f_lineno}')
            print('ZSDA BYOL proj only')
            exit()
            # return self.head_q(self.resnet(x, proj=True)[1])

        if similarity: # 基本到不了这里
            print(f'{__file__}:{inspect.currentframe().f_lineno}')
            print('ZSDA BYOL similarity only')
            exit()
            # pred, feat = self.resnet(x, proj=True)
            # feat = nn.functional.normalize(feat, dim=1)
            # pred_2, feat_2 = self.resnet(y, proj=True)
            # feat_2 = nn.functional.normalize(feat_2, dim=1)
            # return pred, pred_2, feat, feat_2

        if dual or train_head: # 必执行这部分
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print('ZSDA BYOL dual or train_head')

            # ---------------------------------------------------------------------------------
            # 学生端对两种亮度图像处理
            pred_d, feat_d = self.yolo(day, proj=True)
            pred_n, feat_n = self.yolo(night, proj=True)
            # ---------------------------------
            # 调试有无错误
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print('len(feat_d) =', len(feat_d))
            # for i, f in enumerate(feat_d):
            #     print(f'feat_d[{i}].shape =', f.shape)
            # ---------------------------------

            # 输入 x
            feat_qd = self.pred(self.head_q(feat_d))
            feat_qd = [nn.functional.normalize(feat_qd[i], dim=1) for i in range(len(feat_qd))]
            
            # 输入 y
            feat_qn = self.pred(self.head_q(feat_n))
            feat_qn = [nn.functional.normalize(feat_qn[i], dim=1) for i in range(len(feat_qn))]

            # ---------------------------------
            # 调试有无错误
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print('len(feat_qd) =', len(feat_qd))
            # for i, f in enumerate(feat_qd):
            #     print(f'feat_qd[{i}].shape =', f.shape)
            # ---------------------------------
            # ---------------------------------------------------------------------------------



            # ---------------------------------------------------------------------------------
            # 教师端对两种亮度图像处理
            with torch.no_grad():
                feat_kd = self.head_k(self.encoder_k(day, proj=True)[1])
                feat_kd = [nn.functional.normalize(feat_kd[i], dim=1) for i in range(len(feat_kd))]

            with torch.no_grad():
                feat_kn = self.head_k(self.encoder_k(night, proj=True)[1])
                feat_kn = [nn.functional.normalize(feat_kn[i], dim=1) for i in range(len(feat_kn))]
                
            # ---------------------------------
            # 调试有无错误
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print('len(feat_kd) =', len(feat_kd))
            # for i, f in enumerate(feat_kd):
            #     print(f'feat_kd[{i}].shape =', f.shape)
            # ---------------------------------
            # ---------------------------------------------------------------------------------
            
            if dual: # 必执行这部分
                # print(f'{__file__}:{inspect.currentframe().f_lineno}')
                # print('ZSDA BYOL dual branch')

                self._momentum_update_key_encoder()
                return pred_d, pred_n, feat_qd, feat_kn, feat_qn, feat_kd
            else:
                print(f'{__file__}:{inspect.currentframe().f_lineno}')
                print('ZSDA BYOL train head branch')
                exit()

                if update:
                    self._momentum_update_key_head()
                return feat_qd, feat_kn, feat_qn, feat_kd
            
        else:
            print(f'{__file__}:{inspect.currentframe().f_lineno}')
            print('ZSDA BYOL single branch')
            exit()
            return self.resnet(x, proj=False)


if __name__ == '__main__':
    print('Printing RefineNet model definition, then exiting.')
    m = ResNet_BYOL(20, pretrained=True,
                       bn_running_stats=True, invariant=None)
    print(m)
    x = torch.randn(2, 3, 1024, 2048)
    print(m(x).size())

class proj_head(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(proj_head, self).__init__()

        self.fc1 = nn.Linear(in_channel, out_channel)
        self.bn1 = nn.BatchNorm1d(out_channel)
        self.fc2 = nn.Linear(out_channel, out_channel)
        self.relu = nn.ReLU(inplace=True)

        init.kaiming_normal_(self.fc1.weight)
        init.kaiming_normal_(self.fc2.weight)

    def forward(self, x,):

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)

        return x

class pred_head(nn.Module):
    def __init__(self, out_channel):
        super(pred_head, self).__init__()
        self.in_features = out_channel

        self.fc1 = nn.Linear(out_channel, out_channel)
        self.bn1 = nn.BatchNorm1d(out_channel)
        self.fc2 = nn.Linear(out_channel, out_channel)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x,):

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)

        return x

class proj_det(nn.Module):
    def __init__(self, in_channels=[], anchors=None,):
        super().__init__()

        # print(f'in_channels = {in_channels}')
        self.nl = len(anchors)  # number of detection layers 金字塔层数
        self.na = len(anchors[0]) // 2  # number of anchors 3
        self.nd = 128 # 指定的编码输出数
        self.outch = self.nd * self.na
        # in_c, out_c, kernel_size
        self.m = nn.ModuleList(nn.Conv2d(x, self.outch, 1) for x in in_channels)  
        # in_channels 中为每层输入特征的 通道数 [128, 256, 512]

    def forward(self, x,):
        # print(f'input proj_det shape is: proj[-1]-{x[-1].shape}, proj[-2]-{x[-2].shape}, proj[-3]-{x[-3].shape}')

        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv (B, Ci, Hi, Wi) -> (B, na*nd, Hi, Wi)

        # print(f'output proj_det shape is: proj[-1]-{x[-1].shape}, proj[-2]-{x[-2].shape}, proj[-3]-{x[-3].shape}')
        # exit()
        return x # (B, na*nd, Hi, Wi)

class pred_det(nn.Module):
    def __init__(self, in_channels, anchors=None,):
        super().__init__()

        self.nl = len(anchors)  # number of detection layers 金字塔层数
        # in_c, out_c, kernel_size
        self.m = nn.ModuleList(nn.Conv2d(in_channels, in_channels, 1) for _ in range(self.nl))

    def forward(self, x,):
        # print(f'input pred_det shape is: pred[-1]-{x[-1].shape}, pred[-2]-{x[-2].shape}, pred[-3]-{x[-3].shape}')

        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv (B, Ci, Hi, Wi) -> (B, na*nd, Hi, Wi)

        # print(f'output pred_det shape is: pred[-1]-{x[-1].shape}, pred[-2]-{x[-2].shape}, pred[-3]-{x[-3].shape}')
        # exit()
        return x # (B, na*nd, Hi, Wi)



