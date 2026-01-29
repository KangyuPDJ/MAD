import torch
class dua_network(torch.nn.Module):
    def __init__(self,weak_model,strong_model, n_classes=3, n_blocks=4, pretrained=False, mode='instance', aggregation='max',
                 weights="IMAGENET1K_V2", backbone="Res_18"):
        super(dua_network, self).__init__()

        self.model1 = weak_model
        self.model2 = strong_model
        self.backbone = backbone
        self.n_classes = n_classes
        self.mode = mode
        self.aggregation = aggregation
        self.pretrained = pretrained
        if self.backbone == "RN50":
            self.nfeats = 4 * (512 // (2 ** (4 - n_blocks)))
        else:
            self.nfeats = 512 // (2 ** (4 - n_blocks))

        self.classifier = torch.nn.Conv2d(in_channels=self.nfeats * 2, out_channels=self.n_classes, kernel_size=(1, 1),
                                          bias=False)

    def forward(self,x,y,reshape_cam=True):
        _, _, H, W = x.size()
        pred1,fea1,cam1  =self.model1(x)
        pred2,fea2,cam2 = self.model2(y)
        feature = torch.cat((fea1, fea2), dim=1)
        fea1 = fea1.reshape(fea1.size(0), -1)
        fea2 = fea2.reshape(fea2.size(0), -1)
        self.embedding = feature
        # Output cams logits
        cam = self.classifier(feature)
        if reshape_cam:
            cam = torch.nn.functional.interpolate(cam, size=(H, W), mode='bilinear', align_corners=True)

        # Image-level output
        if self.mode == 'instance':
            if self.aggregation == 'max':
                pred = torch.squeeze(torch.nn.AdaptiveMaxPool2d(1)(cam))
            if self.aggregation == 'mean':
                pred = torch.squeeze(torch.nn.AdaptiveAvgPool2d(1)(cam))
        elif self.mode == 'embedding':
            if self.aggregation == 'max':
                embedding = torch.nn.AdaptiveMaxPool2d(1)(x)
            if self.aggregation == 'mean':
                embedding = torch.nn.AdaptiveMaxPool2d(1)(x)
            pred = torch.squeeze(self.classifier(embedding))
        return pred1,pred2,pred,cam1,cam2,cam,fea1,fea2