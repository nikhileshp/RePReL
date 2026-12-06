# Services stopped to free memory for the gpt-oss:120b probe

Stopped 2026-12-06 15:09 CST with `docker stop` (no rm/down/prune: containers, volumes and data are kept).
Chrome was also closed (SIGTERM, exited cleanly; it restores its tabs on next start).

Every container below has restart policy `always`: it stays stopped until the Docker
daemon restarts (for example at a reboot), then starts again by itself.

## Running containers before the stop (`docker ps`)

```
CONTAINER ID   NAMES                                                                         IMAGE                                                                       STATUS                    project
cabae073c887   nuclio-local-storage-reader                                                   gcr.io/iguazio/alpine:3.20                                                  Up 49 minutes             
68fc6b167d53   nuclio-nuclio-tf-faster-rcnn-inception-v2-coco                                cvat.tf.faster_rcnn_inception_v2_coco:latest                                Up 49 minutes (healthy)   
b036f33c7fc6   nuclio-nuclio-pth-shiyinzhang-iog                                             cvat.pth.shiyinzhang.iog:latest                                             Up 49 minutes (healthy)   
b8fe749c735a   nuclio-nuclio-pth-mmpose-hrnet32                                              cvat.pth.mmpose.hrnet32:latest                                              Up 49 minutes (healthy)   
577522833f7c   nuclio-nuclio-pth-facebookresearch-sam-vit-h                                  cvat.pth.facebookresearch.sam.vit_h:latest                                  Up 49 minutes (healthy)   
adebd4d30127   nuclio-nuclio-pth-facebookresearch-detectron2-retinanet-r101                  cvat.pth.facebookresearch.detectron2.retinanet_r101:latest                  Up 49 minutes (healthy)   
83dd4930b1fe   nuclio-nuclio-pth-dschoerk-transt                                             cvat.pth.dschoerk.transt:latest                                             Up 49 minutes (healthy)   
73e282cd4613   nuclio-nuclio-openvino-omz-public-mask-rcnn-inception-resnet-v2-atrous-coco   cvat.openvino.omz.public.mask_rcnn_inception_resnet_v2_atrous_coco:latest   Up 49 minutes (healthy)   
ddf3a84bfd05   nuclio-nuclio-openvino-omz-intel-face-detection-0205                          cvat.openvino.omz.intel.face-detection-0205:latest                          Up 49 minutes (healthy)   
0f2e4de03f2f   nuclio-nuclio-onnx-wongkinyiu-yolov7                                          cvat.onnx.wongkinyiu.yolov7:latest                                          Up 49 minutes (healthy)   
44b3b12877af   cvat_worker_annotation                                                        cvat/server:dev                                                             Up 49 minutes             cvat
416304b0bc6d   cvat_server                                                                   cvat/server:dev                                                             Up 49 minutes             cvat
679f0773d8d9   nuclio                                                                        quay.io/nuclio/dashboard:1.15.9-amd64                                       Up 49 minutes (healthy)   cvat
1dfeabc2d31f   cvat_ui                                                                       cvat/ui:dev                                                                 Up 49 minutes             cvat
fdc212cdf6a9   cvat_worker_consensus                                                         cvat/server:dev                                                             Up 49 minutes             cvat
4a67364333c7   cvat_worker_quality_reports                                                   cvat/server:dev                                                             Up 49 minutes             cvat
dc9e92624397   cvat_worker_webhooks                                                          cvat/server:dev                                                             Up 49 minutes             cvat
2cd6af55b2ba   cvat_worker_import                                                            cvat/server:dev                                                             Up 49 minutes             cvat
c298e381cb05   cvat_worker_chunks                                                            cvat/server:dev                                                             Up 49 minutes             cvat
4cad35d0bc27   cvat_worker_export                                                            cvat/server:dev                                                             Up 49 minutes             cvat
1d0855b12e18   cvat_worker_utils                                                             cvat/server:dev                                                             Up 49 minutes             cvat
1b64aa44af75   cvat_vector                                                                   timberio/vector:0.26.0-alpine                                               Up 49 minutes             cvat
6ccf6326dad5   traefik                                                                       traefik:v3.6                                                                Up 49 minutes             cvat
07b4fffd7c91   cvat_db                                                                       postgres:15-alpine                                                          Up 49 minutes             cvat
d2360ad27339   cvat_clickhouse                                                               clickhouse/clickhouse-server:23.11-alpine                                   Up 49 minutes             cvat
657202721fc4   cvat_redis_inmem                                                              redis:7.2.11-alpine                                                         Up 49 minutes             cvat
1363d1efdfdf   cvat_grafana                                                                  grafana/grafana-oss:10.1.2                                                  Up 49 minutes             cvat
710f16bd8afa   cvat_opa                                                                      openpolicyagent/opa:1.12.2                                                  Up 49 minutes             cvat
a63fae90292b   cvat_redis_ondisk                                                             apache/kvrocks:2.12.1                                                       Up 49 minutes (healthy)   cvat
59e942b0f99b   open-webui                                                                    ghcr.io/open-webui/open-webui:main                                          Up 49 minutes (healthy)   
```

## Stopped (CVAT compose project `cvat` in /home/nick/Projects/nesycook/cvat, and nuclio functions)

- cvat_clickhouse
- cvat_db
- cvat_grafana
- cvat_opa
- cvat_redis_inmem
- cvat_redis_ondisk
- cvat_server
- cvat_ui
- cvat_vector
- cvat_worker_annotation
- cvat_worker_chunks
- cvat_worker_consensus
- cvat_worker_export
- cvat_worker_import
- cvat_worker_quality_reports
- cvat_worker_utils
- cvat_worker_webhooks
- nuclio
- nuclio-local-storage-reader
- nuclio-nuclio-onnx-wongkinyiu-yolov7
- nuclio-nuclio-openvino-omz-intel-face-detection-0205
- nuclio-nuclio-openvino-omz-public-mask-rcnn-inception-resnet-v2-atrous-coco
- nuclio-nuclio-pth-dschoerk-transt
- nuclio-nuclio-pth-facebookresearch-detectron2-retinanet-r101
- nuclio-nuclio-pth-facebookresearch-sam-vit-h
- nuclio-nuclio-pth-mmpose-hrnet32
- nuclio-nuclio-pth-shiyinzhang-iog
- nuclio-nuclio-tf-faster-rcnn-inception-v2-coco
- traefik

Left running: open-webui (not CVAT or nuclio).

## Start them again

```bash
docker start cvat_clickhouse cvat_db cvat_grafana cvat_opa cvat_redis_inmem cvat_redis_ondisk cvat_server cvat_ui cvat_vector cvat_worker_annotation cvat_worker_chunks cvat_worker_consensus cvat_worker_export cvat_worker_import cvat_worker_quality_reports cvat_worker_utils cvat_worker_webhooks nuclio nuclio-local-storage-reader nuclio-nuclio-onnx-wongkinyiu-yolov7 nuclio-nuclio-openvino-omz-intel-face-detection-0205 nuclio-nuclio-openvino-omz-public-mask-rcnn-inception-resnet-v2-atrous-coco nuclio-nuclio-pth-dschoerk-transt nuclio-nuclio-pth-facebookresearch-detectron2-retinanet-r101 nuclio-nuclio-pth-facebookresearch-sam-vit-h nuclio-nuclio-pth-mmpose-hrnet32 nuclio-nuclio-pth-shiyinzhang-iog nuclio-nuclio-tf-faster-rcnn-inception-v2-coco traefik 
```
