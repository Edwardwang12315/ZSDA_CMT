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
        region_per_layer = [[] for _ in range(nl)] 
        # 存储每个类别的区域特征
        # regions = {i: [] for i in range(self.nc)}  # 假设有self.det.nc个类别
        
        def wh_iou(bwh: torch.Tensor, awh: torch.Tensor):
            """
            bwh: (Rl,2)  bbox wh
            awh: (3,2)   anchor wh
            return: (Rl,3)
            """
            # intersection
            inter = torch.min(bwh[:, None, 0], awh[None, :, 0]) * torch.min(bwh[:, None, 1], awh[None, :, 1])
            # union
            union = (bwh[:, None, 0] * bwh[:, None, 1]) + (awh[None, :, 0] * awh[None, :, 1]) - inter + 1e-12
            return inter / union

        # 遍历 batch 中每一张图的 det_b (Rl, 6)
        for b, det_b in enumerate(det):
            # det_b.numel is 12 
            # det_b.numel is 0
            # print(f'det_b.numel is {det_b.numel()}') 

            if det_b is None or det_b.numel() == 0:
                continue
            x1, y1, x2, y2, cls = det_b[:, 0], det_b[:, 1], det_b[:, 2], det_b[:, 3], det_b[:,5].long() # (Rl,)
            Rl = det_b.shape[0] # 图上目标数量
            # det bbox中心点位置
            xc, yc = (x1+x2)/2.0, (y1+y2)/2.0
            bw, bh = (x2 - x1).clamp(min=1.0), (y2 - y1).clamp(min=1.0)
            bwh = torch.stack([bw, bh], dim=1)  # (Rl,2)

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
                gy_normal, gx_normal = neigh[...,0],neigh[...,1] # (Rl, 9)

                # anchor计算选用 shape: (1,3,1,1,2) -> (3,2)
                awh = self.det.anchor_grid[layer][0, :, 0, 0, :].detach()   # (3,2)
                ious = wh_iou(bwh, awh)                                     # (Rl,3)
                a_id = ious.argmax(dim=1).long() + layer * 3                # (Rl,)

                b_normal = torch.full(
                    (Rl, 9),
                    fill_value=b,
                    device=device,
                    dtype=torch.long,
                )  # (Rl, 9) 对应每个 (gy_n, gx_n) 位置的 batch 索引
                cls_normal = cls.view(-1, 1).expand(-1, 9) # (Rl,1) -> (Rl,9)
                a_normal = a_id.view(-1, 1).expand(-1, 9)

                # 整理为纯list格式
                b_normal, gy_normal, gx_normal, cls_normal, a_normal = b_normal.reshape(-1), gy_normal.reshape(-1), gx_normal.reshape(-1), cls_normal.reshape(-1), a_normal.reshape(-1) # (Rl * 9, )
                # 堆成 (Rb*9, 4)：[b, gy, gx, cls, anchor_id]
                region = torch.stack([b_normal, gy_normal, gx_normal, cls_normal, a_normal], dim=1)
                region_per_layer[layer].append(region)

        # list -> tensor
        regions = []
        for layer in range(nl):
            if region_per_layer[layer]:
                regions.append(torch.cat(region_per_layer[layer], dim=0))  # (N_l, 4)
            else:
                regions.append(torch.zeros((0, 5), device=device, dtype=torch.long))

            # 拆出每layer中的 gy gx 填入list
            # b_all[layer].append(b_normal)
            # gy_all[layer].append(neigh[...,0])
            # gx_all[layer].append(neigh[...,1])

            # 整理为list[dict]格式
            # for region in range(Rl):
            #     class_idx = cls[region].item()  # 获取当前检测框的类别索引
            #     # print(f'class idx is {class_idx}')
            #     regions[class_idx].append({
            #         'b': b_normal[region],  # batch索引
            #         'gy': neigh[region, :, 0],  # y坐标
            #         'gx': neigh[region, :, 1],  # x坐标
            #     })
        
        # region
        # --------------------------------------------------------
        # b_all is [[tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0], # Rl * 周围9格 每个值表示batch序号-每个[]内应该是同一个值
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')], 
        #           [tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')], 
        #           [tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
        #                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], device='cuda:0')]
        #         ] # [nl, Rl, 9]
        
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

        # regions is {0: [
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([17, 17, 17, 18, 18, 18, 19, 19, 19], device='cuda:0'), 
        #                  'gx': tensor([17, 18, 19, 17, 18, 19, 17, 18, 19], device='cuda:0')}, 
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([ 8,  8,  8,  9,  9,  9, 10, 10, 10], device='cuda:0'), 
        #                  'gx': tensor([ 8,  9, 10,  8,  9, 10,  8,  9, 10], device='cuda:0')}, 
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([3, 3, 3, 4, 4, 4, 5, 5, 5], device='cuda:0'), 
        #                  'gx': tensor([3, 4, 5, 3, 4, 5, 3, 4, 5], device='cuda:0')}], 
        #             1: [
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([29, 29, 29, 30, 30, 30, 31, 31, 31], device='cuda:0'), 
        #                  'gx': tensor([29, 30, 31, 29, 30, 31, 29, 30, 31], device='cuda:0')}, 
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([14, 14, 14, 15, 15, 15, 16, 16, 16], device='cuda:0'), 
        #                  'gx': tensor([14, 15, 16, 14, 15, 16, 14, 15, 16], device='cuda:0')}, 
        #                 {'b': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0], device='cuda:0'), 
        #                  'gy': tensor([6, 6, 6, 7, 7, 7, 8, 8, 8], device='cuda:0'), 
        #                  'gx': tensor([6, 7, 8, 6, 7, 8, 6, 7, 8], device='cuda:0')}], 
        #             2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: [], 10: [], 11: []
        #             }
        
        # print(f'{__file__}:{inspect.currentframe().f_lineno}')
        # print(f'b_all is {b_all}')
        # print(f'gy_all is {gy_all}')
        # print(f'gx_all is {gx_all}')
        # print(f'regions is {regions}')
        # exit()
        # ----------------------------------------------------------
        # endregion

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
            
            # 得到region(可以直接被使用的)  [layers, b, gy, gx, cls]
            # result length is 3
            # regions[0] shape is torch.Size([18, 5])
            # regions is tensor([[ b, gy, gx, cls, anchor_id],* 9 * Rl], device='cuda:0')

            regions = self.pred_2_region(pred_d)
            
            # ---------------------------------
            # 调试有无错误
            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print(f'result length is {len(regions)}')
            # for i in range(len(regions)):
            #     print(f'regions[{i}] shape is {regions[i].shape}') # [1, 3*(20*20 + 40*40 + 80*80), 17]
            #     print(f'regions is {regions[i][:]}')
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
            # feat_kd[0].shape = torch.Size([2, 3, 80, 80, 128])
            # feat_kd[1].shape = torch.Size([2, 3, 40, 40, 128])
            # feat_kd[2].shape = torch.Size([2, 3, 20, 20, 128])

            # print(f'{__file__}:{inspect.currentframe().f_lineno}')
            # print('len(feat_kd) =', len(feat_kd))
            # for i, f in enumerate(feat_kd):
            #     print(f'feat_kd[{i}].shape =', f.shape)
            # exit()
            # ---------------------------------


            # ------------------------------
            # 这部分负责取出region区域的特征
            # ------------------------------
            if len(regions) == 0:
                return
            
            # 自定义的带温度系数的对比学习损失
            class SupConLoss(nn.Module):
                def __init__(self, temperature=0.07):
                    super(SupConLoss, self).__init__()
                    self.temperature = temperature

                def forward(self, features, labels):
                    # 计算特征之间的余弦相似度
                    similarity_matrix = torch.matmul(features, features.T)  # (N, N)
                    labels = labels.unsqueeze(1)  # 将标签扩展为列向量
                    mask = torch.eq(labels, labels.T).float()  # 标签相同为1，不同为0

                    # 用温度系数进行缩放
                    exp_similarity_matrix = torch.exp(similarity_matrix / self.temperature)
                    exp_similarity_matrix = exp_similarity_matrix * mask  # 只保留同类之间的相似度

                    # 对比损失：每个样本的正样本相似度除以所有样本的相似度和
                    positive_similarity = exp_similarity_matrix.diagonal()  # 取对角线为正样本
                    negative_similarity = exp_similarity_matrix.sum(dim=1) - positive_similarity
                    loss = -torch.log(positive_similarity / negative_similarity)

                    return loss.mean()

            # 初始化对比损失函数
            contrastive_loss_fn = SupConLoss(temperature=0.1)

            # 提取特征的函数
            def extract_features(feat, regions):
                '''
                取出3*3全部特征

                :param feat: torch.Size([2, 3, 80, 80, 128])
                :param regions: region is torch.Size([Rl*9, 4])

                返回:[Rl*9,128]
                '''
                b = regions[:,0]  # batch index
                gy = regions[:,1]  # y坐标
                gx = regions[:,2]  # x坐标
                cls = regions[:,3]
                a_id = regions[:,4]

                b_split = b[:, None].expand(-1, 9)
                a_split = a_id[:, None].expand(-1, 9)
                print(f'b new shape is {b_split.shape}')
                print(f'a new shape is {a_split.shape}')
                exit()
                obj_feats = feat[b,a_id,gy,gx] # torch.Size([18, 128])
                
                return F.normalize(obj_feats, dim=0)  # [N*9,C]
            

            for layer in range(len(feat_qn)):
                # 每层处理
                obj_feats_student = extract_features(feat_qd[layer], regions[layer])
                exit()
                for cls_id in range(len(regions)):
                    # 从regions中提取特征
                    # print(f'feat_layer is {feat_qd[layer].shape}') # torch.Size([2, 3, 80, 80, 128])
                    # print(f'regions[cls_id] is {regions[cls_id][layer].type}')
                    # print(f'obj_feats is {obj_feats_student.shape}')
                    # print(f'obj_feats is {obj_feats_all.shape}')
                    # exit()
                    obj_feats_student = extract_features(feat_qd[layer], regions[cls_id][layer]) # torch.Size([9, 3, 128])
                    obj_feats_teacher = extract_features(feat_kn[layer], regions[cls_id][layer])

                    # 对提取的特征进行归一化
                    obj_feats_student = nn.functional.normalize(obj_feats_student, dim=1)
                    obj_feats_teacher = nn.functional.normalize(obj_feats_teacher, dim=1)

                    # 拼接学生和教师的特征
                    obj_feats_all = torch.stack([obj_feats_student, obj_feats_teacher], dim=1) # torch.Size([9, 2, 3, 128])

                    # 获取标签
                    # object_labels = data2labels(all_unlabel_data)  # 获取标签，这里你需要根据数据来提供标签

                    # 计算对比损失
                    loss_contrastive_object = contrastive_loss_fn(object_features_all, object_labels)

                    # 记录对比损失
            record_dict[f'loss_contrastive_object_{class_idx}_{feature_level}'] = loss_contrastive_object * 1.0  # 可以替换1.0为一个权重值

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



