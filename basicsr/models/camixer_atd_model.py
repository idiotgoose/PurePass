import torch

from basicsr.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
from .sr_model import SRModel
from .atd_model import ATDModel

from collections import OrderedDict #唯一增加与修改的就是这4行


@MODEL_REGISTRY.register()
class CAMixerATDModel(ATDModel):

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output, loss_ratio = self.net_g(self.lq) #唯一增加与修改的就是这4行

        l_total = 0
        loss_dict = OrderedDict()
        # pixel loss
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix
        # perceptual loss
        l_total += loss_ratio                       #唯一增加与修改的就是这4行
        loss_dict['l_ratio'] = loss_ratio          #唯一增加与修改的就是这4行
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
