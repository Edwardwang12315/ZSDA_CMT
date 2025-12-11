from wsgiref import headers
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import inspect
from models.yolo import Model
from utils.general import non_max_suppression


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

        self.head_q = proj_det(in_channels=model_st.model[-1].inch, anchors=anchors, IsEnd=False)
        self.head_k = proj_det(in_channels=model_st.model[-1].inch, anchors=anchors, IsEnd=True)
        self.pred = pred_det(in_channels=self.head_q.outch, anchors=anchors, IsEnd=True) # 作者强调了该 “预测器” 非常重要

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

        self.det = model_st.model[-1]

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

    def pred_2_region(self, pred):
        """
        需要pred处理得到det: (bs,Rl,6)  [x1, y1, x2, y2, conf, cls] * bs * Rl
        strides: tensor([8., 16., 32.])  # 每个检测层的 stride

        返回:
        中心点所在3*3grid的坐标-不同分辨率下
        regions格式: 包含(b, gy, gx)
                使用dict存储寻址
                [
                    {
                        "b": b_idx_layer0, # (R0,) R0指代检测到目标数量
                        "gy": gy_layer0,
                        "gx": gx_layer0,
                    },
                    {
                        "b": b_idx_layer1,
                        "gy": gy_layer1,
                        "gx": gx_layer1,
                    },
                    ...
                ]
                按region筛选feats方法:
                for layer_num in range(len(feats)):
                    feat = feats[layer_num]
                    b = regions[layer_num]["b"]
                    ......
                    feat_tar = feat[b, :, gy, gx]
        """
        device = pred[0].device
        nl = len(pred)
        stride = self.stride

        # -----------------------------------------------
        # 预测转为检测结果
        det = self.pred_2_result(pred)
        batchsize = len(det)
        # 校验传入参数是否格式合规
        # det[0] shape is torch.Size([12, 6])
        # det[1] shape is torch.Size([5, 6]) (region_l, info)

        # stride(默认) is tensor([ 8., 16., 32.], device='cuda:0')

        # feat[0] shape is torch.Size([2, 3, 80, 80, 128])
        # feat[1] shape is torch.Size([2, 3, 40, 40, 128])
        # feat[2] shape is torch.Size([2, 3, 20, 20, 128])

        # pred[0] shape is torch.Size([2, 3, 80, 80, 17])
        # pred[1] shape is torch.Size([2, 3, 40, 40, 17])
        # pred[2] shape is torch.Size([2, 3, 20, 20, 17])

        # print(f'{__file__}:{inspect.currentframe().f_lineno}')
        # print(f'stride is {stride}')
        # for i in range(nl):
        #     print(f'pred[{i}] shape is {pred[i].shape}')
        # for i in range(batchsize):
        #     print(f'det[{i}] shape is {det[i].shape}')
        # -----------------------------------------------

        # -------------------------------------------------------
        # 设定det方便后续代码验证
        det = [
                    torch.tensor(  # 第 0 张图两个框
                        [
                            [100., 100., 190., 190., 0.9, 0.],  # [x1, y1, x2, y2, conf, cls]
                            [200., 200., 290., 290., 0.8, 1.],
                        ],
                        device=device,
                        dtype=torch.float32,
                    ),
                    torch.zeros((0, 6), device=device),   # 第 1 张图没有框
                    ]

        # if det.numel() == 0: # 返回这个 tensor 里元素的总个数
        #     # exit()
        #     return [
        #     {
        #         "b" : det.new_zeros((0, 9), dtype=torch.long), # 没det结果, det对应的图片batch id自然为0
        #         "gy": det.new_zeros((0, 9), dtype=torch.long),
        #         "gx": det.new_zeros((0, 9), dtype=torch.long),
        #     }for _ in range(nl)
        #     ]

        # 按层存放累积的 b / gy / gx
        b_all  = [[] for _ in range(nl)]  # 每层一个 list，里面装很多 (M_b, 9) 的 tensor
        gy_all = [[] for _ in range(nl)]
        gx_all = [[] for _ in range(nl)]
        regions = [] # 最后
        
        # 遍历 batch 中每一张图的 det_b (Rl, 6)
        for b, det_b in enumerate(det):
            # det_b.numel is 12 
            # det_b.numel is 0
            # print(f'det_b.numel is {det_b.numel()}') 

            if det_b is None or det_b.numel() == 0:
                continue
            x1, y1, x2, y2 = det_b[:, 0], det_b[:, 1], det_b[:, 2], det_b[:, 3] # (Rl,)
            Rl = det_b.shape[0] # 图上目标数量

            # det bbox中心点位置
            xc, yc = (x1+x2)/2.0, (y1+y2)/2.0

            grid_center = []
            offsets =torch.tensor(
                    [
                        [-1, -1],
                        [-1,  0],
                        [-1,  1],
                        [ 0, -1],
                        [ 0,  0],
                        [ 0,  1],
                        [ 1, -1],
                        [ 1,  0],
                        [ 1,  1],
                    ],
                    device=device,
                ) # (9, 2)
            for layer in range(nl): # 计算该中心在不同layer上的位置
                s = stride[layer]
                # gx = tensor([18, 30], device='cuda:0')
                gx = (xc / s).floor().long()
                gy = (yc / s).floor().long()

                # print(f'x1 x2 = {gx}')
                # print(f'y1 y2 = {gy}')
                # gy=[y1, y2] gx=[x1, x2]

                # ------------------------------------------------------
                # stack([gy, gx], dim=1) = [
                #                           [y1, x1],
                #                           [y2, x2],
                #                           ] (Rl,2)---stack dim=1 相当于竖着依次堆放gy和gx
                # stack.unsqueeze(1) = [   [ [y1,y2] ], [ [x1,x2] ]   ] (n,1,2)
                # 利用unsqueeze和广播机制,找到中心点周围3*3个网格
                grid_center = torch.stack([gy, gx], dim=1).unsqueeze(1)  # (Rl, 1, 2) 检测中心所在网格
                neigh = grid_center + offsets.unsqueeze(0) # 检测中心3x3区域 (Rl, 9, 2) Rl目标数
               
                b_normal = torch.full(
                    (Rl, 9),
                    fill_value=b,
                    device=device,
                    dtype=torch.long,
                )  # (M_b, 9) 对应每个 (gy_n, gx_n) 位置的 batch 索引

                # 拆出每layer中的 gy gx 填入list
                b_all[layer].append(b_normal)
                gy_all[layer].append(neigh[...,0])
                gx_all[layer].append(neigh[...,1])
        for layer in range(nl):
            regions.append(
                {
                    "b":torch.cat(b_all[layer], dim=0),
                    "gy":torch.cat(gy_all[layer], dim=0),
                    "gx":torch.cat(gx_all[layer], dim=0),
                }
            )
        
        # --------------------------------------------------------
        # b_all is [[tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')], 
        #           [tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')], 
        #           [tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')]
        #         ]
        
        # gy_all is [[tensor([[17, 17, 17, 18, 18, 18, 19, 19, 19],
        #                     [29, 29, 29, 30, 30, 30, 31, 31, 31]], device='cuda:0')], 
        #            [tensor([[ 8,  8,  8,  9,  9,  9, 10, 10, 10],
        #                     [14, 14, 14, 15, 15, 15, 16, 16, 16]], device='cuda:0')], 
        #            [tensor([[3, 3, 3, 4, 4, 4, 5, 5, 5],
        #                     [6, 6, 6, 7, 7, 7, 8, 8, 8]], device='cuda:0')]
        #         ]
        
        # gx_all is [[tensor([[17, 18, 19, 17, 18, 19, 17, 18, 19],
        #                     [29, 30, 31, 29, 30, 31, 29, 30, 31]], device='cuda:0')], 
        #            [tensor([[ 8,  9, 10,  8,  9, 10,  8,  9, 10],
        #                     [14, 15, 16, 14, 15, 16, 14, 15, 16]], device='cuda:0')], 
        #            [tensor([[3, 4, 5, 3, 4, 5, 3, 4, 5],
        #                     [6, 7, 8, 6, 7, 8, 6, 7, 8]], device='cuda:0')]
        #         ]

        # regions is [
        #             {'b': tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                           [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0'), 
        #              'gy': tensor([[17, 17, 17, 18, 18, 18, 19, 19, 19],
        #                            [29, 29, 29, 30, 30, 30, 31, 31, 31]], device='cuda:0'), 
        #              'gx': tensor([[17, 18, 19, 17, 18, 19, 17, 18, 19],
        #                            [29, 30, 31, 29, 30, 31, 29, 30, 31]], device='cuda:0')
        #                 }, 

        #             {'b': tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                           [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0'), 
        #              'gy': tensor([[ 8,  8,  8,  9,  9,  9, 10, 10, 10],
        #                            [14, 14, 14, 15, 15, 15, 16, 16, 16]], device='cuda:0'), 
        #              'gx': tensor([[ 8,  9, 10,  8,  9, 10,  8,  9, 10],
        #                            [14, 15, 16, 14, 15, 16, 14, 15, 16]], device='cuda:0')
        #                 }, 
                        
        #             {'b': tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                           [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0'), 
        #              'gy': tensor([[3, 3, 3, 4, 4, 4, 5, 5, 5],
        #                            [6, 6, 6, 7, 7, 7, 8, 8, 8]], device='cuda:0'), 
        #              'gx': tensor([[3, 4, 5, 3, 4, 5, 3, 4, 5],
        #                            [6, 7, 8, 6, 7, 8, 6, 7, 8]], device='cuda:0')
        #                 }
        #             ]
        
        # print(f'{__file__}:{inspect.currentframe().f_lineno}')
        # print(f'b_all is {b_all}')
        # print(f'gy_all is {gy_all}')
        # print(f'gx_all is {gx_all}')
        # print(f'regions is {regions}')
        # exit()
        # ----------------------------------------------------------

        return regions
    
    def pred_2_result(self, pred):
        # pred 是训练模式下 Detect 返回的 list: [P3, P4, P5] 每个 (bs, na, ny, nx, no)
        z = []
        for i in range(self.det.nl):
            # pred[i] 这里已经是 (bs, na, ny, nx, no)，不用再做 conv
            bs, na, ny, nx, no = pred[i].shape
            if self.det.dynamic or self.det.grid[i].shape[2:4] != pred[i].shape[2:4]:
                self.det.grid[i], self.det.anchor_grid[i] = self.det._make_grid(nx, ny, i)
                # self.det.grid[i] 包含xy两个值
            # 按推理解码 xy, wh, conf，拼成 y，append 到 z 里
            xy, wh, conf = pred[i].sigmoid().split((2, 2, self.det.nc + 1), 4)
            xy = (xy * 2 + self.det.grid[i]) * self.det.stride[i]  # xy 放大并加入grid基础坐标
            wh = (wh * 2) ** 2 * self.det.anchor_grid[i]  # wh 放大
            y = torch.cat((xy, wh, conf), 4)
            z.append(y.view(bs, na * nx * ny, no))
        det = torch.cat(z, 1) # 整理全部金字塔层预测为一体

        det = non_max_suppression(det) # 得到输出bbox (x1, y1, x2, y2, conf, cls)
        
        # for nl in range(len(feat)):
        #     feat_nl = feat[nl] # torch.Size([2, 3, 80, 80, 128])
        #     for bs in range(len(pred)):
        #         feat_nl = self.feat_filter(pred[bs], self.det.stride, feat_nl[bs,:,:,:,:])
        

        # feat_nl = self.feat_filter(pred[bs], self.det.stride, feat_nl[bs,:,:,:,:])

        return det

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
            
            # 得到region(可以直接被使用的)
            # region_objcontrast = self.pred_2_region(pred_d)
            
            # ---------------------------------
            # 调试有无错误
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print(f'result length is {len(result_d)}')
            # for i in range(len(result_d)):
            #     print(f'result_d[{i}] shape is {result_d[i].shape}') # [1, 3*(20*20 + 40*40 + 80*80), 17]
            #     print(f'result is {result_d[i][:3]}')
            # exit()
            # ---------------------------------

            # 输入 x 
            # feat [(bs,na,Hi,Wi,nd), (bs,na,Hi,Wi,nd), (bs,na,Hi,Wi,nd)]
            feat_qd = self.pred(self.head_q(feat_d))
            feat_qd = [nn.functional.normalize(feat_qd[i], dim=1) for i in range(len(feat_qd))]
            
            # 输入 y
            feat_qn = self.pred(self.head_q(feat_n))
            feat_qn = [nn.functional.normalize(feat_qn[i], dim=1) for i in range(len(feat_qn))]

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
    def __init__(self, in_channels=[], anchors=None, IsEnd=False):
        super().__init__()

        # print(f'in_channels = {in_channels}')
        self.nl = len(anchors)  # number of detection layers 金字塔层数
        self.na = len(anchors[0]) // 2  # number of anchors 3
        self.nd = 128 # 指定的编码输出数
        self.outch = self.nd * self.na
        self.transfer = IsEnd
        # in_c, out_c, kernel_size
        self.m = nn.ModuleList(nn.Conv2d(x, self.outch, 1) for x in in_channels)  
        # in_channels 中为每层输入特征的 通道数 [128, 256, 512]

    def forward(self, x,):
        # print(f'input proj_det shape is: proj[-1]-{x[-1].shape}, proj[-2]-{x[-2].shape}, proj[-3]-{x[-3].shape}')

        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv (B, Ci, Hi, Wi) -> (B, na*nd, Hi, Wi)
            if self.transfer:
                # print(f'{__file__}:{inspect.currentframe().f_lineno}')
                bs, _, ny, nx = x[i].shape  # x(bs,na*nd,Hi,Wi) to x(bs,na,Hi,Wi,nd)
                x[i] = x[i].view(bs, self.na, self.nd, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        return x # (B, na*nd, Hi, Wi)

class pred_det(nn.Module):
    def __init__(self, in_channels, anchors=None, IsEnd=True):
        super().__init__()

        self.nl = len(anchors)  # number of detection layers 金字塔层数
        self.na = len(anchors[0]) // 2  # number of anchors 3
        self.nd = 128 # 指定的编码输出数
        # in_c, out_c, kernel_size
        self.m = nn.ModuleList(nn.Conv2d(in_channels, in_channels, 1) for _ in range(self.nl))
        self.transfer = IsEnd

    def forward(self, x,):
        # print(f'input pred_det shape is: pred[-1]-{x[-1].shape}')

        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv (B, Ci, Hi, Wi) -> (B, na*nd, Hi, Wi)
            if self.transfer:
                # print(f'{__file__}:{inspect.currentframe().f_lineno}')
                bs, _, ny, nx = x[i].shape  # x(bs,na*nd,Hi,Wi) to x(bs,na,Hi,Wi,nd)
                x[i] = x[i].view(bs, self.na, self.nd, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        return x 



