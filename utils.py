import captum
from captum.attr import Occlusion
import torch
import torch.nn.functional as F
from functorch import jacrev, vmap
import matplotlib.pyplot as plt

plt.rcParams['pdf.fonttype'] = 42

def compute_imp_scores_multi(model, pts, view, tx,    
                             baseline_pts=0., baseline_view=0., baseline_tx=0.):
    """
    Compute the "gradient absolute value" importance scores for the three input branches and concatenate into [B, D_total].
    Returns:
      imp_all: Tensor of shape [B, D_total]
      splits: (D_pts_flat, D_view_flat, D_tx_flat)  used for subsequent reverse-mapping masking
    """
    B = pts.shape[0]
    # 1) prepare requires_grad
    p = pts.clone().detach().requires_grad_(True)
    v = view.clone().detach().requires_grad_(True)
    t = tx.clone().detach().requires_grad_(True)
    print('finish clone and detach')

    # 2) forward + backward
    y = model(p, v, t)            # [B, O]
    y_scalar = y.sum()            # aggregate to scalar
    y_scalar.backward()
    print('finish forward and backward')

    # 3) gradient absolute value -> importance
    imp_p = p.grad.abs()          # [B, N_pts, D_pts]
    imp_v = v.grad.abs()          # [B, N_view, D_view]
    imp_t = t.grad.abs()          # [B, N_tx, D_tx]
    print('finish compute gradient')

    # 4) flatten and concatenate
    imp_p_flat = imp_p.view(B, -1)   # [B, Dp = N_pts*D_pts]
    imp_v_flat = imp_v.view(B, -1)   # [B, Dv]
    imp_t_flat = imp_t.view(B, -1)   # [B, Dt]
    imp_all   = torch.cat([imp_p_flat, imp_v_flat, imp_t_flat], dim=1)
    return imp_all, (imp_p_flat.size(1), imp_v_flat.size(1), imp_t_flat.size(1))


def mask_features_multi(pts, view, tx, splits, mask_idx, baseline_vals):
    """
    Given mask_idx (a global index list of length k), set the corresponding flattened positions to the baseline value.
    splits = (Dp, Dv, Dt)
    baseline_vals = (b_pts, b_view, b_tx)
    """
    Dp, Dv, Dt = splits
    b_p, b_v, b_t = baseline_vals

    # clone inputs
    p = pts.clone()
    v = view.clone()
    t = tx.clone()

    for idx in mask_idx:
        if idx < Dp:
            # belongs to pts
            flat = idx
            # compute its coordinates in [N_pts, D_pts]:
            n_i = flat // pts.size(2)
            d_i = flat %  pts.size(2)
            p[:, n_i, d_i] = b_p
        elif idx < Dp + Dv:
            flat = idx - Dp
            n_i = flat // view.size(2)
            d_i = flat %  view.size(2)
            v[:, n_i, d_i] = b_v
        else:
            flat = idx - Dp - Dv
            n_i = flat // tx.size(2)
            d_i = flat %  tx.size(2)
            t[:, n_i, d_i] = b_t

    return p, v, t


def compute_morf_lerf_multi(model, pts, view, tx, imp_all, splits,
                            baseline_vals=(0.,0.,0.), steps=None):
    """
    Run the MoRF/LeRF masking experiment based on imp_all ([B, D_total]) and splits,
    returning the triple (selected_steps, morf_mses, lerf_mses):
      - selected_steps: list of ints, the k value used for each MSE computation (item 0 is k=0)
      - morf_mses, lerf_mses: list of floats, length = len(selected_steps)

    Args:
      steps: None or list of ints;
             if None, equivalent to range(1, D_total+1),
             otherwise compute only these k values.
    """
    B = pts.size(0)
    D_total = imp_all.size(1)

    # original output (k=0)
    with torch.no_grad():
        y0 = model(pts, view, tx)
        norm_factor = torch.mean(y0 ** 2).item()

    # sorted indices
    idx_desc = torch.argsort(imp_all, dim=1, descending=True)   # [B, D_total]
    idx_asc  = torch.argsort(imp_all, dim=1, descending=False)  # [B, D_total]

    # prepare the list of steps to compute
    if steps is None:
        selected_steps = list(range(0, D_total+1))
    else:
        # ensure 0 is included and values are within [1, D_total], deduplicated, sorted
        selected_steps = sorted({0} | {k for k in steps if 1 <= k <= D_total})
    print(f'selected steps: {selected_steps}')

    morf_mses = []
    lerf_mses = []

    # compute for each selected k in turn
    for k in selected_steps:
        if k == 0:
            # original version, MSE should be 0
            morf_mses.append(0.0)
            lerf_mses.append(0.0)
            continue

        # take the top k idx for each sample
        mask_m = [idx_desc[i, :k].tolist() for i in range(B)]
        mask_l = [idx_asc[i, :k].tolist()  for i in range(B)]

        # mask each sample in the batch, then concatenate back
        p_m, v_m, t_m = zip(*[
            mask_features_multi(pts[i:i+1], view[i:i+1], tx[i:i+1],
                                splits, mask_m[i], baseline_vals)
            for i in range(B)
        ])
        p_l, v_l, t_l = zip(*[
            mask_features_multi(pts[i:i+1], view[i:i+1], tx[i:i+1],
                                splits, mask_l[i], baseline_vals)
            for i in range(B)
        ])

        p_m = torch.cat(p_m, dim=0); v_m = torch.cat(v_m, dim=0); t_m = torch.cat(t_m, dim=0)
        p_l = torch.cat(p_l, dim=0); v_l = torch.cat(v_l, dim=0); t_l = torch.cat(t_l, dim=0)

        # forward and compute MSE
        y_m = model(p_m, v_m, t_m)
        y_l = model(p_l, v_l, t_l)
        morf_mses.append(F.mse_loss(y_m, y0).item() / norm_factor)
        lerf_mses.append(F.mse_loss(y_l, y0).item() / norm_factor)
        print(f'finish compute morf and lerf for k={k}')

    return selected_steps, morf_mses, lerf_mses

def perturb_points_by_morf(pts, view, tx, sorted_idx, model, steps=10, mode='MoRF'):
    """
    inputs: [batch, points, 3]
    sorted_idx: [batch, points] - indices sorted by point importance
    model: the model
    steps: number of masking steps
    mode: 'MoRF' or 'LeRF'
    """
    batch_size, num_points, _ = pts.shape
    perturbed_outputs = []

    for i in range(0, num_points + 1, num_points // steps):
        p_temp = pts.clone()
        v_temp = view.clone()
        t_temp = tx.clone()

        if mode == 'MoRF':
            to_mask = sorted_idx[:, :i]
        elif mode == 'LeRF':
            to_mask = sorted_idx[:, :i]
        else:
            raise ValueError("mode must be 'MoRF' or 'LeRF'")

        # mask the top i points of each sample (important or unimportant)
        for b in range(batch_size):
            p_temp[b, to_mask[b]] = 0.0  # set to 0 or the mean

        with torch.no_grad():
            y_pred = model(p_temp, v_temp, t_temp)  # output shape is [batch, output_dim]
        perturbed_outputs.append(y_pred)

    return torch.stack(perturbed_outputs)  # [steps+1, batch, output_dim]


def compute_saliency_map(model, input_tensors, batch_size, target_layer=None):
    """
    Compute the saliency map of the model w.r.t. each input, used to explain feature importance.

    Args:
        model: a regression model that accepts multiple inputs and outputs a tensor (e.g. scalar or vector).
        input_tensors: a tuple of three Tensors, each with shape [batch_size, n_samples, dimension].

    Returns:
        saliency_maps: a list, each element is the gradient absolute value of the corresponding input Tensor, with the same shape as the input.
    """
    # ensure gradient tracking is enabled for all inputs

    def forward_hook(module, input, output):
        output.retain_grad()  # ensure this output retains its gradient during backprop
        module._saved_output = output

    if target_layer:
        hook_handle = target_layer.register_forward_hook(forward_hook)

    with torch.enable_grad():
        inputs = []
        for tensor in input_tensors:
            tensor.requires_grad_()
            inputs.append(tensor)
        
        # forward pass to get model output
        output = model(*inputs)  # assume the model accepts three inputs
        # for a regression task, sum the output to get a scalar loss (output.mean() also works)
        loss = output.mean()

        # backward pass to compute gradients of each input
        loss.backward()

        saliency_maps = []
        for tensor in inputs:
            # saliency map is the gradient absolute value
            if target_layer:
                saved_output = target_layer._saved_output
                saliency = saved_output.grad.abs().reshape(batch_size, -1, saved_output.shape[-1]).mean(dim=(-1, -2)) # shape: [batch_size]
                saliency_maps.append(saliency)
            else:
                saliency = tensor.grad.abs().mean(dim=(-1, -2)) # shape: [batch_size]
                saliency_maps.append(saliency)
        if target_layer:
            hook_handle.remove()
    
    return saliency_maps[0].cpu().detach()

def compute_saliency_map_csi(model, input_tensors, shape, target_layer=None):
    """
    Compute the saliency map of the model w.r.t. each input, used to explain feature importance.

    Args:
        model: a regression model that accepts multiple inputs and outputs a tensor (e.g. scalar or vector).
        input_tensors: a tuple of three Tensors, each with shape [batch_size, n_samples, dimension].

    Returns:
        saliency_maps: a list, each element is the gradient absolute value of the corresponding input Tensor, with the same shape as the input.
    """
    # ensure gradient tracking is enabled for all inputs

    def forward_hook(module, input, output):
        output.retain_grad()  # ensure this output retains its gradient during backprop
        module._saved_output = output

    if target_layer:
        hook_handle = target_layer.register_forward_hook(forward_hook)

    with torch.enable_grad():
        inputs = []
        for tensor in input_tensors:
            tensor.requires_grad_()
            inputs.append(tensor)
        
        # forward pass to get model output
        output = model(*inputs)  # assume the model accepts three inputs
        # for a regression task, sum the output to get a scalar loss (output.mean() also works)
        loss = output.mean()

        # backward pass to compute gradients of each input
        loss.backward()

        saliency_maps = []
        for tensor in inputs:
            # saliency map is the gradient absolute value
            if target_layer:
                saved_output = target_layer._saved_output
                saliency = saved_output.grad.abs().reshape(shape[0], shape[1], shape[2], saved_output.shape[-1]).mean(dim=-1) # shape: [batch_size]
                saliency_maps.append(saliency)
            else:
                saliency = tensor.grad.abs().mean(dim=(-1, -2)) # shape: [batch_size]
                saliency_maps.append(saliency)
        if target_layer:
            hook_handle.remove()
    
    return saliency_maps[0][0].cpu().detach()


def compute_layer_jacobian(model, input_tensors, target_layer):
    """
    Compute the Jacobian matrix of the output of a specified target layer (captured via hook) w.r.t. multiple input tensors (forming a tuple).

    Args:
        model (torch.nn.Module): the model instance.
        input_tensors (tuple of torch.Tensor): a tuple of model inputs,
            where each tensor may have shape [sample_dim] (single sample) or [batch_size, ...] (batched).
            The function detaches each tensor and sets requires_grad=True internally.
        target_layer (torch.nn.Module): the target layer whose output is captured via hook.

    Returns:
        jacobians: a tuple, each element being the Jacobian for the corresponding tensor in input_tensors;
            for a single sample, the shape is [flattened_target_output, *input_tensor.shape];
            for batched input (assuming the batch dimension is dim 0), the shape is [batch_size, flattened_target_output, *input_tensor.shape].
    """
    model.eval()
    # process inputs: ensure each tensor is detached with requires_grad=True
    inputs = list(t[0].detach().clone().requires_grad_(True) for t in input_tensors)

    # define a dict to store the target layer output
    activation = {}

    # define the hook function to capture the target layer output
    def hook_fn(module, input, output):
        activation['output'] = output

    # register the hook
    hook_handle = target_layer.register_forward_hook(hook_fn)

    # define a wrapper function: takes multiple tensors as input, returns the flattened 1D vector of the target layer output
    def model_with_hook(*inputs):
        activation.clear()  # clear the previous activation before each call
        _ = model(*inputs)
        if 'output' not in activation:
            raise RuntimeError("Hook failed to capture the target layer output; please check the target_layer setting")
        return activation['output'].view(-1)

    # determine whether the input is batched: assume a batch dimension exists if the first tensor's ndim > 1
    batched = inputs[0].ndim > 2
    if not batched:
        # single sample case: directly use jacrev to compute the Jacobian
        jac = jacrev(model_with_hook)(*inputs)
    else:
        # batched case: use vmap to vectorize over the batch dimension
        jac = vmap(jacrev(model_with_hook))(*inputs)

    # remove the hook
    hook_handle.remove()
    
    return jac

def encode_pga_point(x: torch.Tensor) -> torch.Tensor:
    """
    Encode the [B, C, P, 3] point coordinates into the 16-dim multivector of PGA G3,0,1 [B, C, P, 16].
    """
    B, C, P, _ = x.shape
    mv = x.new_zeros(B, C, P, 16)
    # e1^e2^e3 index 11
    mv[..., 11] = 1.0
    # e0^e2^e3 index 12 <- x
    mv[..., 12] = x[..., 0]
    # e0^e3^e1 index 13 <- y
    mv[..., 13] = x[..., 1]
    # e0^e1^e2 index 14 <- z
    mv[..., 14] = x[..., 2]
    return mv