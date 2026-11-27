import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedWeightedMSELoss(nn.Module):
    """
    Masked Weighted Mean Squared Error Loss for Fuzzy Label Regression.
    
    The loss function forces the model to pay more attention to actual plastic mulch regions.
    It applies a dynamic weight based on the target value:
        weight = 1.0 + alpha * target
    
    It also applies a quality mask to block backpropagation from noisy / unconfident regions
    derived from the rule-based generation step.
    """
    def __init__(self, alpha=4.0, eps=1e-6, hard_negative_weight=3.0, hard_negative_thresh=0.10):
        super(MaskedWeightedMSELoss, self).__init__()
        self.alpha = alpha
        self.eps = eps
        self.hard_negative_weight = hard_negative_weight
        self.hard_negative_thresh = hard_negative_thresh

    def forward(self, pred, target, mask=None):
        """
        Args:
            pred (Tensor): Model predictions, shape [B, 1, H, W] in range [0, 1]
            target (Tensor): Fuzzy labels, shape [B, 1, H, W] in range [0, 1]
            mask (Tensor, optional): Quality mask, shape [B, 1, H, W], 1 for valid, 0 for ignore.
        """
        # 1. Base MSE loss per pixel
        base_loss = F.mse_loss(pred, target, reduction='none')
        
        # 2. Dynamic Weighting (Higher weight for higher mulch fraction)
        weight = 1.0 + self.alpha * target
        
        # [NEW] 3. Hard Negative Weighting (抑制幻觉高估)
        if self.hard_negative_weight > 1.0:
            weight = torch.where(target < self.hard_negative_thresh, weight * self.hard_negative_weight, weight)
        
        # 4. Apply weights and mask
        weighted_loss = base_loss * weight
        
        if mask is not None:
            # Ensure mask is broadcastable and of correct type
            mask = mask.to(weighted_loss.dtype)
            weighted_loss = weighted_loss * mask
            
            # 4. Average only over valid pixels
            valid_pixels = mask.sum()
            loss = weighted_loss.sum() / (valid_pixels + self.eps)
        else:
            loss = weighted_loss.mean()
            
        return loss
