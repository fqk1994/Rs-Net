"""V1 four-column deep supervision with current v2 P/S losses and EMA."""
import math

from rsnet.models.ps_v2_model import PSModelV2
from rsnet.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class RSNetPSModel(PSModelV2):
    def __init__(self,opt):
        super().__init__(opt)
        count=self.net_g.num_subnet
        self.stage_weights=list(opt['train'].get('deep_supervision',{}).get(
            'stage_weights',[(i+1)/count for i in range(count)]))
        if len(self.stage_weights)!=count or any(not math.isfinite(w) or w<0 for w in self.stage_weights) or not any(self.stage_weights):
            raise ValueError('Deep supervision requires one finite nonnegative weight per RSNet column.')

    def compute_loss_components(self,batch):
        inp,target_p,target_s=batch[:3]
        output=self.net_g.forward_components(inp)
        if len(output['stages'])!=len(self.stage_weights):
            raise RuntimeError('RSNet column count differs from the deep-supervision weights.')
        pixel_keys=('pix_p','pix_s','cons_l1','cons_mse')
        components={key:inp.new_zeros(()) for key in pixel_keys}
        self.last_stage_loss_components=[]
        for weight,stage in zip(self.stage_weights,output['stages']):
            raw_error=stage['raw_p'].float()+stage['raw_s'].float()-inp.float()
            terms={'pix_p':self.cri_pix(stage['p'],target_p),
                   'pix_s':self.cri_pix(stage['s'],target_s),
                   'cons_l1':raw_error.abs().mean(),'cons_mse':raw_error.square().mean()}
            contributions={key:weight*self.lw[key]*value for key,value in terms.items()}
            for key,value in contributions.items():
                components[key]=components[key]+value
            self.last_stage_loss_components.append({key:value.detach() for key,value in contributions.items()})
        # As in v1, expensive perceptual/FK supervision is final-column only.
        # Keep v2's LPIPS outlier masking and pre-projection reconstruction.
        components.update(self.perceptual_loss_components(output, inp, target_p, target_s))
        for key,target in (('p',target_p),('s',target_s)):
            weight=self.lw['fk_'+key]
            components['fk_'+key]=(weight*self.cri_fk(output[key],target)
                                    if weight else output[key].sum()*0.)
        return components,output

    def training_step(self,batch,batch_idx):
        total=super().training_step(batch,batch_idx)
        options=dict(on_step=True,on_epoch=True,sync_dist=True,batch_size=batch[0].shape[0])
        for index,terms in enumerate(self.last_stage_loss_components,1):
            for key,value in terms.items():
                self.log(f'train/stage_{index}/loss_{key}',value,**options)
        return total
