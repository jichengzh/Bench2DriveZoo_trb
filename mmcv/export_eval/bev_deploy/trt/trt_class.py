import torch
import sys
sys.path.insert(0, "/home/ziyuan/DL4AGX/AV-Solutions/vad-trt/export_eval")
sys.path.insert(0, "/home/ziyuan/DL4AGX/AV-Solutions/vad-trt")
from mmcv.export_eval.bev_deploy.hook import HookHelper, Hook
from mmcv.export_eval.bev_deploy.trt.inference import InferTrt
from mmcv.export_eval.bev_deploy.patch.bevformer.patch import (
    patch_spatial_cross_attn_forward,
    patch_point_sampling,
    patch_bevformer_encoder_forward,
    fn_lidar2img,
    fn_canbus,
)
from mmcv.export_eval.patch.patch_head import (
    patch_VADHead_select_and_pad_query,
    patch_VADHead_select_and_pad_pred_map,
    patch_VADPerceptionTransformer_get_bev_features,
)
from mmcv.export_eval.patch.patch_rotate import rotate

# 5) 用 TensorRT 替换 extract_img_feat
class TrtExtractImgFeatHelper(object):
    def __init__(self) -> None:
        self.infer = InferTrt()
        # 按你的实际 engine 路径修改 ↓
        self.infer.read("/home/ziyuan/DL4AGX/AV-Solutions/vad-trt/export_eval/scratch/vadv1.extract_img_feat/vadv1.extract_img_feat.fp16.engine")
        print("TRT extract_img_feat engine loaded")

    def get_func(self):
        me = self
        def trt_extract_img_feat(self, img, img_metas, len_queue=None):
            torch.cuda.synchronize()
            dev = img.device
            # 形状必须与 engine 输出匹配；若是 FP16 引擎，建议 dtype=torch.float16
            feat_shapes = [[1, 6, 256, 12, 20]]
            img_feats = [torch.empty(size=s, dtype=torch.float32, device=dev) for s in feat_shapes]
            args = [img.data_ptr()] + [f.data_ptr() for f in img_feats]
            me.infer.forward(args)
            torch.cuda.synchronize()
            return img_feats
        return trt_extract_img_feat

# 6) 用 TensorRT 替换 pts_bbox_head.forward（含 prev_bev/无 prev_bev 两种 engine）
class TrtPtsBboxHeadHelper(object):
    def __init__(self) -> None:
        self.infer = InferTrt()
        self.infer.read("/home/ziyuan/DL4AGX/AV-Solutions/vad-trt/export_eval/scratch/vadv1.pts_bbox_head.forward/vadv1.pts_bbox_head.forward.engine")
        print("TRT head(engine-NoPrev) loaded")
        self.infer_prev = InferTrt()
        self.infer_prev.read("/home/ziyuan/DL4AGX/AV-Solutions/vad-trt/export_eval/scratch/vadv1_prev.pts_bbox_head.forward/vadv1_prev.pts_bbox_head.forward.engine")
        print("TRT head(engine-Prev) loaded")
        self.func = None  # 保留原函数以便需要时回退

    def get_func(self):
        me = self
        def trt_pts_bbox_head_fwd(self, mlvl_feats, img_metas, prev_bev=None, only_bev=False,
                                  ego_his_trajs=None, ego_lcf_feat=None):
            dev = mlvl_feats[0].device
            m = fn_lidar2img(img_metas)
            # 100,100 以及 voxel 尺寸按你导出时的设定
            m = fn_canbus(mlvl_feats[0], m, 100, 100, [0.6, 0.3])
            lidar2img = m[0]["lidar2img"].to(dev)
            can_bus = m[0]["can_bus"]  # 已在 fn_canbus 填充
            torch.cuda.synchronize()

            # 构建输出缓冲（形状需与 engine 的 bindings 对齐）
            lut = [
                ("bev_embed",             [10000, 1, 256]),
                ("all_cls_scores",        [3, 1, 300, 10]),
                ("all_bbox_preds",        [3, 1, 300, 10]),
                ("all_traj_preds",        [3, 1, 300, 6, 12]),
                ("all_traj_cls_scores",   [3, 1, 300, 6]),
                ("map_all_cls_scores",    [3, 1, 100, 3]),
                ("map_all_bbox_preds",    [3, 1, 100, 4]),
                ("map_all_pts_preds",     [3, 1, 100, 20, 2]),
                ("enc_cls_scores",        None),
                ("enc_bbox_preds",        None),
                ("map_enc_cls_scores",    None),
                ("map_enc_bbox_preds",    None),
                ("map_enc_pts_preds",     None),
                ("ego_fut_preds",         [1, 3, 6, 2]),
            ]
            ret = {}
            # 组装输入指针（注意绑定顺序必须与构建 engine 时一致）
            if prev_bev is not None:
                args = [
                    mlvl_feats[0].data_ptr(),
                    m[0]["can_bus"].data_ptr(),
                    m[0]["shift"].data_ptr(),
                    lidar2img.data_ptr(),
                    prev_bev.data_ptr(),
                ]
                engine = me.infer_prev
            else:
                args = [
                    mlvl_feats[0].data_ptr(),
                    m[0]["shift"].data_ptr(),
                    lidar2img.data_ptr(),
                    m[0]["can_bus"].data_ptr(),
                ]
                engine = me.infer

            for k, shp in lut:
                if shp is None:
                    ret[k] = None
                else:
                    ret[k] = torch.empty(size=shp, dtype=torch.float32, device=dev)
                    args.append(ret[k].data_ptr())

            engine.forward(args)
            torch.cuda.synchronize()
            return ret
        return trt_pts_bbox_head_fwd
