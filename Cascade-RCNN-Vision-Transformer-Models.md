## Cascade RCNN Vision Transformer Models (Pretrained models from Detectron2 & models trained with COCO + NightOwls data)
| Model    | Test Image Size | Train Image Size  | Box Head FC | Data    | Epochs |  AP  |  AP50  |  AP75  |  APs  |  APm  |  APl  |  AR1  |  AR10  |  AR100  |  ARs  |  ARm  |  ARl  |
|:---------|:---------------:|:-----------------:|:-----------:|:--------|:------:|:----:|:------:|:------:|:-----:|:-----:|:-----:|:-----:|:------:|:-------:|:-----:|:-----:|:-----:|
| MViTv2&#8209;B |            1024 |              1024 |        1024 |COCO     |   N/A  | 55.6 |  74.5  |  60.6  | 39.9  | 59.5  | 70.9  | 40.2  |  64.1  |  67.0   | 51.2  | 71.1  | 80.7  |
| MViTv2&#8209;B |            1024 |              1024 |        1024 |NightOwls|   N/A  | 39.4 |  79.9  |  32.0  | 12.3  | 40.3  | 58.2  | 29.8  |  48.4  |  48.5   | 31.0  | 48.5  | 67.3  |
| MViTv2&#8209;B |             640 |              1024 |        1024 |COCO     |   N/A  | 52.3 |  71.2  |  56.4  | 32.9  | 56.6  | 70.7  | 38.9  |  60.7  |  63.1   | 42.3  | 67.9  | 80.7  |
| MViTv2&#8209;B |             640 |              1024 |        1024 |NightOwls|   N/A  | 38.8 |  77.5  |  31.9  | 12.6  | 38.9  | 59.2  | 29.0  |  47.2  |  47.3   | 29.3  | 47.2  | 67.3  |
| MViTv2&#8209;B |             640 |               640 |        1024 |COCO     |  10.8  | 52.0 |  71.0  |  56.3  | 32.6  | 56.5  | 69.9  | 38.6  |  60.3  |  62.9   | 42.8  | 67.8  | 80.1  |
| MViTv2&#8209;B |             640 |               640 |        1024 |NightOwls|  10.8  | 48.8 |  89.3  |  47.3  | 31.1  | 49.0  | 61.7  | 35.6  |  57.6  |  57.6   | 46.0  | 57.5  | 70.5  |
| MViTv2&#8209;B |             512 |               512 |         512 |COCO     |    10  | 49.0 |  67.7  |  53.1  | 27.7  | 54.2  | 68.3  | 37.1  |  57.6  |  59.8   | 37.3  | 65.7  | 79.4  |
| MViTv2&#8209;B |             512 |               512 |         512 |NightOwls|    10  | 46.4 |  87.3  |  42.4  | 27.2  | 46.6  | 61.1  | 34.2  |  55.3  |  55.3   | 41.8  | 55.2  | 70.4  |
| MViTv2&#8209;B |             512 |               512 |        1024 |COCO     |    10  | 49.8 |  68.5  |  53.9  | 28.2  | 54.9  | 68.8  | 37.6  |  58.2  |  60.5   | 38.2  | 66.5  | 79.1  |
| MViTv2&#8209;B |             512 |               512 |        1024 |NightOwls|    10  | 46.6 |  87.5  |  43.0  | 27.9  | 46.8  | 61.3  | 34.3  |  55.3  |  55.4   | 42.2  | 55.3  | 70.3  |
| MViTv2&#8209;B |             512 |               512 |        1280 |COCO     |    
| MViTv2&#8209;B |             512 |               512 |        1280 |NightOwls|    
| ViT-B          |            1024 |              1024 |        1024 |COCO     |   N/A  | 54.0 |  72.2  |  58.8  | 36.5  | 57.8  | 69.1  | 39.7  |  63.0  |  65.7   | 47.7  | 69.7  | 79.3  |
| ViT-B          |            1024 |              1024 |        1024 |NightOwls|   N/A  | 39.3 |  79.7  |  32.0  | 11.6  | 40.2  | 57.7  | 29.4  |  48.7  |  48.8   | 31.1  | 48.9  | 66.7  |
| ViT-B          |             640 |              1024 |        1024 |COCO     |   N/A  | 50.9 |  69.2  |  55.0  | 30.8  | 55.4  | 68.5  | 38.0  |  59.5  |  61.9   | 41.5  | 67.4  | 79.1  |
| ViT-B          |             640 |              1024 |        1024 |NightOwls|   N/A  | 38.1 |  76.6  |  31.0  | 11.1  | 38.8  | 57.1  | 28.6  |  47.2  |  47.3   | 29.5  | 47.3  | 66.0  |
| ViT-B          |             640 |               640 |         640 |COCO     |   8.7  | 49.5 |  68.0  |  53.6  | 30.0  | 54.3  | 67.6  | 37.5  |  58.7  |  61.1   | 40.1  | 66.7  | 79.0  |
| ViT-B          |             640 |               640 |         640 |NightOwls|   8.7  | 47.1 |  86.9  |  44.6  | 27.1  | 47.4  | 61.7  | 34.3  |  55.8  |  55.8   | 40.4  | 56.2  | 70.0  |

## Reading
- Cascade RCNN: Delving into High Quality Object Detection - https://arxiv.org/abs/1712.00726
- Cascaded Pose Regression - https://ieeexplore.ieee.org/document/5540094, https://pdollar.github.io/files/papers/DollarCVPR10pose.pdf
- Decoupled Weight Decay Regularization - https://arxiv.org/abs/1711.05101, https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- Exploring Plain Vision Transformer Backbones for Object Detection - https://arxiv.org/abs/2203.16527
- MViTv2: Improved Multiscale Vision Transformers for Classification and Detection - https://arxiv.org/abs/2112.01526
