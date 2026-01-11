我想探索一下后处理的工作 你知道我在说什么吗？ 
   SegResNetDS全图推理而非patch推理 这是其一 
   我看到了一名作者的方法 非常有趣 # This Python 3 
   environment comes with many helpful analytics 
   libraries installed
   # It is defined by the kaggle/python Docker 
   image: https://github.com/kaggle/docker-python
   # For example, here's several helpful packages 
   to load

   import numpy as np # linear algebra
   import pandas as pd # data processing, CSV file 
   I/O (e.g. pd.read_csv)

   # Input data files are available in the 
   read-only "../input/" directory 
   # For example, running this (by clicking run or 
   pressing Shift+Enter) will list all files under 
   the input directory
   import matplotlib.pyplot as plt
   import os
   from PIL import Image
   # You can write up to 20GB to the current 
   directory (/kaggle/working/) that gets preserved
    as output when you create a version using "Save
    & Run All" 
   # You can also write temporary files to 
   /kaggle/temp/, but they won't be saved outside 
   of the current session
   ADDED NEW FEATURES
   Find Normal to flow of sheets.
   Find Seeds for Geodesic Veronoi or other similar
    methods.
   Geodesic Voronoi and a similar Euclidian method
   Estimating Number of Sheets
   EDF Visualization
   IMPORTANT NOTE :
   The "prediction_volume.tif" will automatically 
   be saved when you run compute button in the 
   mini-app, and prediction will be saved based on 
   the settings selected. Which then you are 
   supposed to use throughout the notebook to try 
   various post processing steps, also update the 
   paths for your probability predictions, I am too
    lazy to provide some samples and currently 
   can't give my predictions as I still am 
   competing.

   Summary
   This is a basic notebook, to observe probability
    outputs of your models via various standard 
   techniques, like quantiles, std of predictions, 
   Histogram.
   You can compute your competition metric score.
   It also has an interactive widget, to find best 
   probability thresholds for inference, if you are
    not using the given topological refinements, 
   simply use thigh=tlow in the slider to find the 
   best threshold for you.
   I made this to fine tune some hyperparamters for
    post processing.
   Currently two train-cases are hardcoded, 
   1004283650 and 1006462223. 1006462223 is quite 
   tough.
   def load_tif_volume(path):
       """
       Memory optimized loader. Pre-allocates array
    to avoid 
       memory spike during stacking.
       """
       
       img = Image.open(path)
       W, H = img.size
       Z = getattr(img, 'n_frames', 1)
       
       print(f"Loading {path} ({Z}x{H}x{W})...")
       
       # Pre-allocate buffer (Standard RAM)
       vol = np.zeros((Z, H, W), dtype=np.uint8)
       
       for i in range(Z):
           try:
               img.seek(i)
               # Write directly to buffer
               vol[i] = np.array(img, 
   dtype=np.uint8)
           except EOFError:
               break
               
       return vol
   Paths of your predictions

   hardcoded for .npy can be changed very simply
   pred1p = "/kaggle/input/50-epochs-occlusion/prob
   abilities_npy/1004283650_prob.npy"
   pred2p = "/kaggle/input/50-epochs-occlusion/prob
   abilities_npy/1006462223_prob.npy"
   pred3p = "/kaggle/input/50-epochs-occlusion/prob
   abilities_npy/1182039038_prob.npy"
   # pred4p = "/kaggle/input/250-epochs-highres/nnU
   Net_results/Dataset100_VesuviusSurface/nnUNetTra
   iner_500epochs__nnUNetResEncUNetMPlans__3d_fullr
   es/fold_all/validation/1370134939.tif"
   gt1p = "/kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1004283650.tif"
   gt2p = "/kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1006462223.tif"
   gt3p = "/kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1182039038.tif"
   gt4p = "/kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1370134939.tif"
   Loading files
   vol1 and vol2 are our probability volumes
   gt1 and gt2 are ground truths/ labels
   inp_1 and inp_2 are the inputs
   vol1= np.load(pred1p)
   vol2= np.load(pred2p)
   # vol1 = load_tif_volume(pred1p)
   # vol2 = load_tif_volume(pred2p)
   gt1 =load_tif_volume(gt1p)
   gt2 =load_tif_volume(gt2p)
   inp_1 =load_tif_volume("/kaggle/input/vesuvius-c
   hallenge-surface-detection/train_images/10042836
   50.tif")
   inp_2 =load_tif_volume("/kaggle/input/vesuvius-c
   hallenge-surface-detection/train_images/10064622
   23.tif")
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1004283650.tif 
   (320x320x320)...
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1006462223.tif 
   (320x320x320)...
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_images/1004283650.tif 
   (320x320x320)...
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_images/1006462223.tif 
   (320x320x320)...
   vol3= np.load(pred3p)
   # vol4= np.load(pred4p)
   # vol3 = load_tif_volume(pred3p)
   # vol4 = load_tif_volume(pred4p)

   gt3 =load_tif_volume(gt3p)
   # gt4 =load_tif_volume(gt4p)
   inp_3 =load_tif_volume("/kaggle/input/vesuvius-c
   hallenge-surface-detection/train_images/11820390
   38.tif")
   # inp_4 =load_tif_volume("/kaggle/input/vesuvius
   -challenge-surface-detection/train_images/975031
   774.tif")
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_labels/1182039038.tif 
   (320x320x320)...
   Loading /kaggle/input/vesuvius-challenge-surface
   -detection/train_images/1182039038.tif 
   (320x320x320)...
   # vol1, vol2 = vol1.reshape(320,320,320,2), 
   vol2.reshape(320,320,320,2)
   # vol1 = vol1[:,:,:,1:2].reshape(320,320,320)
   # vol2 = vol2[:,:,:,1:2].reshape(320,320,320)
   vol1.shape
   (320, 320, 320)
   from ipywidgets import interact
   import ipywidgets as widgets
   import panel as pn
   Simple Interactive window
   to visualize input, pred, and the ground truth 
   side by side

   def explore_side_by_side(gt, pred,inp):
       """
       Creates an interactive slider to scroll 
   through the Z-axis.
       """
       # 1. Determine the maximum depth based on 
   your array shape (H, W, Depth)
       max_z = gt.shape[2] - 1
       
       # 2. Define the callback function that runs 
   every time the slider moves
       def plot_slice(z):
           fig, axs = plt.subplots(1, 3, 
   figsize=(12, 4))
           
           # Ground Truth
           axs[0].imshow(gt[z,:,:], cmap='gray')
           axs[0].set_title(f"GT (z={z})")
           
           # Prediction
           axs[1].imshow(pred[z,:,:], cmap='gray')
           axs[1].set_title(f"Pred (z={z})")


           axs[2].imshow(inp[z,:,:],cmap = "gray")
           axs[2].set_title("input (z={z})")
           
           
           for ax in axs: ax.axis('off')
           plt.show()

       # 3. Create the widget
       interact(plot_slice, 
                z=widgets.IntSlider(min=0, 
   max=max_z, step=1, value=max_z//2, 
   description='Slice Z:'))
   explore_side_by_side(gt1,vol1,inp_1) 
   ##1004283650
   interactive(children=(IntSlider(value=159, 
   description='Slice Z:', max=319), Output()), 
   _dom_classes=('widget-…
   explore_side_by_side(gt2,vol2,inp_2) 
   ##1006462223
   interactive(children=(IntSlider(value=159, 
   description='Slice Z:', max=319), Output()), 
   _dom_classes=('widget-…
   explore_side_by_side(gt3,vol3,inp_3) 
   interactive(children=(IntSlider(value=159, 
   description='Slice Z:', max=319), Output()), 
   _dom_classes=('widget-…
   # explore_side_by_side(gt4,vol4,inp_4) 
   !pip install connected-components-3d 
   import cc3d


   import numpy as np

   from scipy.spatial.distance import cdist
   from scipy.optimize import linear_sum_assignment
   from scipy.ndimage import convolve
   from scipy.ndimage import gaussian_filter
   Requirement already satisfied: 
   connected-components-3d in 
   /usr/local/lib/python3.11/dist-packages (3.26.1)
   Requirement already satisfied: numpy in 
   /usr/local/lib/python3.11/dist-packages (from 
   connected-components-3d) (1.26.4)
   Requirement already satisfied: mkl_fft in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (1.3.8)
   Requirement already satisfied: mkl_random in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (1.2.4)
   Requirement already satisfied: mkl_umath in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (0.1.1)
   Requirement already satisfied: mkl in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2025.3.0)
   Requirement already satisfied: tbb4py in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2022.3.0)
   Requirement already satisfied: mkl-service in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2.4.1)
   Requirement already satisfied: 
   onemkl-license==2025.3.0 in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2025.3.0)
   Requirement already satisfied: 
   intel-openmp<2026,>=2024 in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2024.2.0)
   Requirement already satisfied: tbb==2022.* in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2022.3.0)
   Requirement already satisfied: tcmlib==1.* in 
   /usr/local/lib/python3.11/dist-packages (from tb
   b==2022.*->mkl->numpy->connected-components-3d) 
   (1.4.0)
   Requirement already satisfied: 
   intel-cmplr-lib-rt in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl_umath->numpy->connected-components-3d) 
   (2024.2.0)
   Requirement already satisfied: 
   intel-cmplr-lib-ur==2024.2.0 in 
   /usr/local/lib/python3.11/dist-packages (from 
   intel-openmp<2026,>=2024->mkl->numpy->connected-
   components-3d) (2024.2.0)
   Widget to fine tune
   This is the widget to fine tune a few 
   hyperparameters for some basic topological post 
   processing
    
   Quantiles and histograms
   fg_probs = vol1[gt1 == 1].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 75)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.31227809543081886 0.6240234375 0.90234375 
   0.95556640625
   fg_probs = vol1[gt1 == 0].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 90)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.20727030420807177 2.682209014892578e-05 
   0.00047469139099121094 0.156982421875
   fg_probs = vol2[gt2 == 1].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 75)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.2806365918052864 0.1722412109375 0.49658203125
    0.7177734375
   fg_probs = vol2[gt2 == 0].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 75)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.21991463323094415 0.0098419189453125 
   0.03326416015625 0.172607421875
   fg_probs = vol3[gt3 == 1].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 75)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.2442204595544079 0.8818359375 0.97119140625 
   0.9873046875
   fg_probs = vol3[gt3 == 0].astype(np.float64)
   mean_fg = fg_probs.mean()
   std_fg  = fg_probs.std()
   q25_fg = np.percentile(fg_probs, 25)
   q50_fg = np.percentile(fg_probs, 50)
   q75_fg = np.percentile(fg_probs, 75)
   print(std_fg,q25_fg,q50_fg,q75_fg)
   0.1571846546126208 1.430511474609375e-05 
   0.00016999244689941406 0.0017747879028320312
   # fg_probs = vol4[gt4 == 1].astype(np.float64)
   # mean_fg = fg_probs.mean()
   # std_fg  = fg_probs.std()
   # q25_fg = np.percentile(fg_probs, 25)
   # q50_fg = np.percentile(fg_probs, 50)
   # q75_fg = np.percentile(fg_probs, 75)
   # print(std_fg,q25_fg,q50_fg,q75_fg)
   # fg_probs = vol4[gt4 == 0].astype(np.float64)
   # mean_fg = fg_probs.mean()
   # std_fg  = fg_probs.std()
   # q25_fg = np.percentile(fg_probs, 25)
   # q50_fg = np.percentile(fg_probs, 50)
   # q75_fg = np.percentile(fg_probs, 75)
   # print(std_fg,q25_fg,q50_fg,q75_fg)
   # print(vol1.shape,vol1.max(),vol1.min())
   import numpy as np
   import matplotlib.pyplot as plt

   def plot_prob_hist(probs, title, bins=200):
       plt.figure(figsize=(6,4))
       plt.hist(probs, bins=bins, density=False)
       plt.yscale('log')
       plt.title(title)
       plt.xlabel("Probability")
       plt.ylabel("Count (log)")
       plt.grid(alpha=0.3)
       plt.show()

   # ---------- VOL1 ----------
   fg1 = vol1[gt1 == 1].astype(np.float64)
   bg1 = vol1[gt1 == 0].astype(np.float64)

   plot_prob_hist(fg1, "VOL1 – FG Probabilities")
   plot_prob_hist(bg1, "VOL1 – BG Probabilities")


   # ---------- VOL2 ----------
   fg2 = vol2[gt2 == 1].astype(np.float64)
   bg2 = vol2[gt2 == 0].astype(np.float64)

   plot_prob_hist(fg2, "VOL2 – FG Probabilities")
   plot_prob_hist(bg2, "VOL2 – BG Probabilities")

   # ---------- VOL3 ----------
   fg3 = vol3[gt3 == 1].astype(np.float64)
   bg3 = vol3[gt3 == 0].astype(np.float64)

   plot_prob_hist(fg3, "VOL3 – FG Probabilities")
   plot_prob_hist(bg3, "VOL3 – BG Probabilities")

   # # ---------- VOL4----------
   # fg4 = vol4[gt4 == 1].astype(np.float64)
   # bg4 = vol4[gt4 == 0].astype(np.float64)

   # plot_prob_hist(fg4, "VOL4 – FG Probabilities")
   # plot_prob_hist(bg4, "VOL4 – BG Probabilities")






   # import numpy as np
   # import matplotlib.pyplot as plt
   # from skimage.filters import meijering
   # from skimage import exposure

   # # 1. Select a slice
   # z_idx = 30
   # prob_slice = vol2[z_idx, :, :]
   # gt_slice = gt2[z_idx, :, :]

   # # 2. Parameters
   # # sigmas: range(1, 4) usually works well for 
   ink lines (1-3px radius)
   # sigmas = range(1, 4)
   # pad_size = 20

   # # 3. Apply Meijering with Padding (Crucial to 
   avoid edge artifacts)
   # # Reflect padding prevents the border from 
   looking like a "cliff"
   # padded_slice = np.pad(prob_slice, pad_size, 
   mode='reflect')
   # ridge_map_padded = meijering(padded_slice, 
   sigmas=sigmas, black_ridges=False)
   # ridge_map = 
   ridge_map_padded[pad_size:-pad_size, 
   pad_size:-pad_size]

   # # 4. Normalize and Threshold
   # # Normalizing helps make the threshold (0.05 -
    0.2) consistent across slices
   # if ridge_map.max() > 0:
   #     ridge_norm = ridge_map / ridge_map.max()
   # else:
   #     ridge_norm = ridge_map

   # final_mask = ridge_norm > 0.15  # Tune this 
   threshold

   # # 5. Visualization
   # fig, ax = plt.subplots(1, 4, figsize=(20, 5))

   # # A. Original Threshold (likely merged)
   # ax[0].imshow(prob_slice > 0.8, cmap='gray')
   # ax[0].set_title(f"Original Threshold (>0.8)")
   # ax[0].axis('off')

   # # B. Meijering Output (Heatmap)
   # im1 = ax[1].imshow(ridge_norm, cmap='inferno')
   # ax[1].set_title("Meijering (Tubeness)")
   # ax[1].axis('off')
   # plt.colorbar(im1, ax=ax[1], fraction=0.046, 
   pad=0.04)

   # # C. Meijering Thresholded
   # ax[2].imshow(final_mask, cmap='gray')
   # ax[2].set_title(f"Meijering Mask (>0.15)")
   # ax[2].axis('off')

   # # D. Ground Truth
   # ax[3].imshow(gt_slice, cmap='gray')
   # ax[3].set_title("Ground Truth")
   # ax[3].axis('off')

   # plt.tight_layout()
   # plt.show()
   The widget
   import numpy as np
   import matplotlib.pyplot as plt
   import ipywidgets as widgets
   from PIL import Image
   from IPython.display import display, 
   clear_output

   from scipy.ndimage import (
       label,
       binary_closing,
       generate_binary_structure,
       binary_propagation,
   )
   from skimage.morphology import 
   remove_small_objects
   from skimage.filters import meijering
   from skimage import exposure

   %matplotlib inline

   # ==========================================
   # 1. HELPERS
   # ==========================================

   def apply_hysteresis_3d(prob_vol, t_low, 
   t_high):
       strong = prob_vol >= t_high
       weak   = prob_vol >= t_low
       struct3d = generate_binary_structure(3, 3)
       return binary_propagation(strong, mask=weak,
    structure=struct3d)

   def apply_hysteresis_2d(prob_slice, t_low, 
   t_high):
       strong = prob_slice >= t_high
       weak   = prob_slice >= t_low
       struct2d = generate_binary_structure(2, 2)
       return binary_propagation(strong, mask=weak,
    structure=struct2d)

   def build_anisotropic_struct(z_radius: int, 
   xy_radius: int):
       z, r = z_radius, xy_radius
       if z == 0 and r == 0: return None
       if z == 0 and r > 0:
           size = 2 * r + 1
           struct = np.zeros((1, size, size), 
   dtype=bool)
           y, x = np.ogrid[-r:r+1, -r:r+1]
           mask = x**2 + y**2 <= r**2
           struct[0] = mask
           return struct
       depth = 2 * z + 1
       size = 2 * r + 1
       struct = np.zeros((depth, size, size), 
   dtype=bool)
       y, x = np.ogrid[-r:r+1, -r:r+1]
       mask = x**2 + y**2 <= r**2
       for dz in range(depth):
           struct[dz] = mask
       return struct

   def apply_anisotropic_closing_3d(mask3d, 
   z_radius: int, xy_radius: int):
       struct = build_anisotropic_struct(z_radius, 
   xy_radius)
       if struct is None: return mask3d
       return binary_closing(mask3d, 
   structure=struct)

   def apply_meijering_slice_safe(img_slice, 
   sigma_range, filter_padding=20):
       padded = np.pad(img_slice, filter_padding, 
   mode='reflect')
       filtered = meijering(padded, 
   sigmas=sigma_range, black_ridges=False)
       if filter_padding > 0:
           return 
   filtered[filter_padding:-filter_padding, 
   filter_padding:-filter_padding]
       return filtered

   # ==========================================
   # 2. INTERACTIVE TOPOLOGY TOOL (FIXED)
   # ==========================================

   class KaggleTopologyOptimizer:
       def __init__(self, prob_volume, gt_volume, 
   spacing=(1, 1, 1)):
           self.vol = 
   prob_volume.astype(np.float32)
           self.gt  = gt_volume
           self.spacing = spacing

           self.out_plot = widgets.Output()
           self.out_log  = widgets.Output()

           style = {'description_width': 'initial'}
           Z = self.vol.shape[0]

           # --- SLIDERS (continuous_update=False 
   to prevent lag) ---
           self.s_z      = widgets.IntSlider(min=0,
    max=Z - 1, value=Z // 2, description='Z 
   Slice:', style=style, continuous_update=False)
           
           # Hysteresis / Simple Threshold
           self.s_tlow   = 
   widgets.FloatSlider(min=0.0, max=1.0, value=0.4,
    step=0.01, description='Hyst Low:',  
   style=style, continuous_update=False)
           self.s_thigh  = 
   widgets.FloatSlider(min=0.0, max=1.0, value=0.8,
    step=0.01, description='Hyst High:', 
   style=style, continuous_update=False)
           
           # Meijering
           self.chk_meij   = 
   widgets.Checkbox(value=False, 
   description='Enable Meijering (Center Only)')
           self.s_margin   = 
   widgets.IntSlider(min=0, max=200, value=50, 
   description='Central Margin:', style=style, 
   continuous_update=False)
           self.s_mthresh  = 
   widgets.FloatSlider(min=0.0, max=1.0, value=0.1,
    step=0.01, description='Tube Thresh:', 
   style=style, continuous_update=False)
           
           # Meijering Tuning
           self.s_msig_min = 
   widgets.IntSlider(min=1, max=5, value=1, 
   description='Sigma Min:', style=style, 
   continuous_update=False)
           self.s_msig_max = 
   widgets.IntSlider(min=2, max=8, value=4, 
   description='Sigma Max:', style=style, 
   continuous_update=False)
           self.s_mpad     = 
   widgets.IntSlider(min=0, max=50, value=20, 
   description='Filter Pad:', style=style, 
   continuous_update=False)

           # Morphology
           self.s_zrad   = widgets.IntSlider(min=0,
    max=5, value=1, description='Close Z Rad:',  
   style=style, continuous_update=False)
           self.s_xyrad  = widgets.IntSlider(min=0,
    max=5, value=0, description='Close XY Rad:', 
   style=style, continuous_update=False)
           self.s_minsize = 
   widgets.IntSlider(min=0, max=2000, value=100, 
   step=50, description='Dust Min:', style=style, 
   continuous_update=False)

           self.btn_compute = 
   widgets.Button(description='Compute Full 3D 
   Metrics', button_style='info')
           self.btn_compute.on_click(self.compute_3
   d_metrics)

           # Explicitly observe all widgets
           widgets_list = [
               self.s_z, self.s_tlow, self.s_thigh,
    
               self.s_zrad, self.s_xyrad, 
   self.s_minsize, 
               self.chk_meij, self.s_msig_min, 
   self.s_msig_max, 
               self.s_mpad, self.s_mthresh, 
   self.s_margin
           ]
           
           for w in widgets_list:
               w.observe(self.update_view, 
   names='value')

           ui = widgets.VBox([
               self.s_z,
               widgets.HTML("<b>1. Base Thresholds 
   (Used for Edges & Hysteresis)</b>"),
               widgets.HBox([self.s_tlow, 
   self.s_thigh]),
               widgets.HTML("<b>2. Meijering Filter
    (Applied to Central Patch)</b>"),
               widgets.HBox([self.chk_meij, 
   self.s_margin]),
               widgets.HBox([self.s_mthresh, 
   self.s_msig_min, self.s_msig_max, self.s_mpad]),
               widgets.HTML("<i>Note: Outside the 
   'Central Margin', we use a simple threshold 
   (Hyst High).</i>"),
               widgets.HTML("<b>3. Morphology & 
   Cleaning</b>"),
               widgets.HBox([self.s_zrad, 
   self.s_xyrad, self.s_minsize]),
               widgets.HTML("<hr>"),
               self.btn_compute
           ])

           display(ui, self.out_plot, self.out_log)
           self.update_view(None)

       def get_processed_slice(self, z):
           prob_slice = self.vol[z]
           h, w = prob_slice.shape
           margin = self.s_margin.value
           
           # --- STRATEGY SELECTION ---
           if self.chk_meij.value:
               # 1. Define Central Patch Mask 
   (Fixed Zero Margin Logic)
               center_mask = 
   np.zeros_like(prob_slice, dtype=bool)
               
               if margin == 0:
                   center_mask[:] = True
               elif margin < h//2 and margin < 
   w//2:
                   center_mask[margin:-margin, 
   margin:-margin] = True
               else:
                   center_mask[:] = True 
               
               # 2. Compute Meijering (Inner)
               s_min = self.s_msig_min.value
               s_max = max(s_min + 1, 
   self.s_msig_max.value)
               f_pad = self.s_mpad.value
               
               tubeness = 
   apply_meijering_slice_safe(prob_slice, 
   range(s_min, s_max), filter_padding=f_pad)
               if tubeness.max() > 0: tubeness /= 
   tubeness.max()
               
               mask_inner = tubeness > 
   self.s_mthresh.value
               
               # 3. Compute Simple Threshold 
   (Outer)
               mask_outer = prob_slice > 
   self.s_thigh.value
               
               # 4. Combine: Inner logic in center,
    Outer logic at borders
               mask2d = np.where(center_mask, 
   mask_inner, mask_outer)
               
           else:
               # Fallback to standard Hysteresis 
   everywhere
               t_low, t_high = self.s_tlow.value, 
   self.s_thigh.value
               mask2d = 
   apply_hysteresis_2d(prob_slice, t_low, t_high)

           # --- MORPHOLOGY ---
           xy_r = self.s_xyrad.value
           if xy_r > 0:
               struct = build_anisotropic_struct(0,
    xy_r)
               from scipy.ndimage import 
   binary_closing as closing_2d
               struct_2d = struct[0] 
               mask2d = closing_2d(mask2d, 
   structure=struct_2d)

           # --- DUST REMOVAL ---
           if self.s_minsize.value > 0:
               mask2d = 
   remove_small_objects(mask2d.astype(bool), 
   min_size=self.s_minsize.value)

           return mask2d

       def update_view(self, change):
           z = self.s_z.value
           m = self.s_margin.value
           
           pred_mask = self.get_processed_slice(z)
           gt_slice  = self.gt[z]

           gt_viz = np.zeros((*gt_slice.shape, 3), 
   dtype=np.float32)
           gt_viz[gt_slice == 1] = [1, 1, 1]  # FG
           gt_viz[gt_slice == 2] = [1, 0, 0]  # 
   Ignore

           with self.out_plot:
               clear_output(wait=True)
               
               fig, axes = plt.subplots(1, 2, 
   figsize=(12, 6))

               axes[0].imshow(gt_viz)
               axes[0].set_title(f"GT 
   (z={z})\nWhite=FG, Red=Ignore", fontsize=13)
               axes[0].axis('off')
               
               # Draw Prediction Image
               axes[1].imshow(pred_mask, 
   cmap="gray")
               
               # --- FIX: Draw Margin Box ALWAY ---
               # We draw this regardless of 
   self.chk_meij.value so you can set it up first
               h, w = pred_mask.shape
               
               if m > 0 and m < h//2 and m < w//2:
                   # x, y, width, height
                   rect = plt.Rectangle((m, m), w -
    2*m, h - 2*m, 
                                        
   linewidth=2, edgecolor='cyan', facecolor='none',
    linestyle='--')
                   axes[1].add_patch(rect)

               title_txt = "Meijering (Center) + 
   Thresh (Edge)" if self.chk_meij.value else 
   "Hysteresis (Full)"
               axes[1].set_title(f"{title_txt} 
   (z={z})", fontsize=13)
               axes[1].axis('off')

               plt.tight_layout()
               plt.show()

       def compute_3d_metrics(self, b):
           with self.out_log:
               clear_output()
               print("⏳ Running full 3D 
   pipeline...")
               
               # --- 1. Generate Base Mask ---
               if self.chk_meij.value:
                   print("- Strategy: Meijering in 
   Center + Simple Threshold at Edge")
                   s_min = self.s_msig_min.value
                   s_max = max(s_min + 1, 
   self.s_msig_max.value)
                   f_pad = self.s_mpad.value
                   thresh_tube = 
   self.s_mthresh.value
                   thresh_simple = 
   self.s_thigh.value
                   margin = self.s_margin.value
                   
                   mask3d = np.zeros_like(self.vol,
    dtype=bool)
                   h, w = self.vol.shape[1], 
   self.vol.shape[2]
                   
                   # Pre-calculate center slice 
   indices
                   if margin == 0:
                        sl_y, sl_x = slice(None), 
   slice(None)
                        has_center = True
                   elif margin < h//2 and margin < 
   w//2:
                        sl_y = slice(margin, h - 
   margin)
                        sl_x = slice(margin, w - 
   margin)
                        has_center = True
                   else:
                        has_center = False
                   
                   for z in 
   range(self.vol.shape[0]):
                       if z % 10 == 0: print(f"  
   Processing slice {z}/{self.vol.shape[0]}...", 
   end='\r')
                       
                       # A. Default to Simple 
   Threshold
                       slice_mask = self.vol[z] > 
   thresh_simple
                       
                       # B. Apply Meijering to 
   Center
                       if has_center:
                           tubeness = 
   apply_meijering_slice_safe(self.vol[z], 
   range(s_min, s_max), filter_padding=f_pad)
                           if tubeness.max() > 0: 
   tubeness /= tubeness.max()
                           slice_mask[sl_y, sl_x] =
    tubeness[sl_y, sl_x] > thresh_tube
                       
                       mask3d[z] = slice_mask
                   print("\n  Hybrid Filtering 
   Complete.")
               else:
                   print("- Applying 3D 
   Hysteresis...")
                   mask3d = 
   apply_hysteresis_3d(self.vol, self.s_tlow.value,
    self.s_thigh.value)

               # --- 2. 3D Anisotropic Closing ---
               z_r, xy_r = self.s_zrad.value, 
   self.s_xyrad.value
               if z_r > 0 or xy_r > 0:
                   print(f"- 3D anisotropic 
   closing: z_radius={z_r}, xy_radius={xy_r}")
                   mask3d = 
   apply_anisotropic_closing_3d(mask3d, z_r, xy_r)

               # --- 3. Dust Removal ---
               mins = self.s_minsize.value
               if mins > 0:
                   print(f"- Removing small 
   components (< {mins} voxels)")
                   mask3d = 
   remove_small_objects(mask3d, min_size=mins)

               # --- 4. Evaluate ---
               print("- Applying ignore mask (GT ==
    2)")
               valid = (self.gt != 2)
               pred_eval = mask3d & valid
               gt_eval   = (self.gt == 1)

               # Save TIFF
               print("- Saving 
   prediction_volume.tif...")
               pred_visual = 
   (pred_eval.astype(np.uint8) * 255)
               imgs = 
   [Image.fromarray(pred_visual[i]) for i in 
   range(pred_visual.shape[0])]
               
   imgs[0].save("prediction_volume.tif", 
   compression="tiff_deflate", save_all=True, 
   append_images=imgs[1:])

               # Metrics
               inter = np.logical_and(pred_eval, 
   gt_eval).sum()
               s_pred = pred_eval.sum()
               s_gt   = gt_eval.sum()
               dice = 2.0 * inter / max(s_pred + 
   s_gt, 1)
               
               print("- Counting Connected 
   Components (26-connectivity)...")
               struct26 = 
   generate_binary_structure(3, 3)
               _, n_pred = label(pred_eval, 
   structure=struct26)
               _, n_gt   = label(gt_eval,   
   structure=struct26)
               
               print("\n✅ 3D Metrics (valid 
   region):")
               print(f"Dice           : 
   {dice:.4f}")
               print(f"Components     : 
   Pred={n_pred}, GT={n_gt}")
               print(f"|Δ components| : {abs(n_pred
    - n_gt)}")
   app = KaggleTopologyOptimizer((vol2*(gt2!=2))[:,
   :,:].astype(np.float32),gt2[:,:,:])
   VBox(children=(IntSlider(value=160, 
   continuous_update=False, description='Z Slice:',
    max=319, style=SliderStyl…
   Output()
   Output()
   The competition metric
   when you click compute in the above widget with 
   some specifications, the prediction is saved in 
   prediction_volume, then run the below code, with
    appropriate ground truth path to get you 
   competition metric evaluation

   import vesuvius_2025_metric_demo as metric
   metric.score_single_tif(gt2p,"/kaggle/working/pr
   ediction_volume.tif",2.0)
   # 0.749
   #0.575 (0.35-0.6)
   from topometrics import 
   compute_leaderboard_score
   pred = load_tif_volume("/kaggle/working/predicti
   on_volume.tif")
   rep = compute_leaderboard_score(
       predictions=pred,
       labels=gt1,
       dims=(0, 1, 2),
       spacing=(1.0, 1.0, 1.0),  # (z, y, x)
       surface_tolerance=2.0,  # in spacing units
       voi_connectivity=26,
       voi_transform="one_over_one_plus",
       voi_alpha=0.3,
       combine_weights=(0.3, 0.35, 0.35),  # (Topo,
    SurfaceDice, VOI)
       fg_threshold=None,  # None => legacy "!= 0";
    else uses "x > threshold"
       ignore_label=2,  # voxels with this GT label
    are ignored
       ignore_mask=None,  # or pass an explicit 
   boolean mask
   )

   print("Leaderboard score:", rep.score)  # scalar
    in [0,1]
   print("Topo score:", rep.topo.toposcore)  # 
   [0,1]
   print("Surface Dice:", rep.surface_dice)  # 
   [0,1]
   print("VOI score:", rep.voi.voi_score)  # (0,1]
   print("VOI split/merge:", rep.voi.voi_split, 
   rep.voi.voi_merge)
    
   Connected Components
   P = vol2
   pip install connected-components-3d
   Requirement already satisfied: 
   connected-components-3d in 
   /usr/local/lib/python3.11/dist-packages (3.26.0)
   Requirement already satisfied: numpy in 
   /usr/local/lib/python3.11/dist-packages (from 
   connected-components-3d) (1.26.4)
   Requirement already satisfied: mkl_fft in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (1.3.8)
   Requirement already satisfied: mkl_random in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (1.2.4)
   Requirement already satisfied: mkl_umath in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (0.1.1)
   Requirement already satisfied: mkl in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2025.3.0)
   Requirement already satisfied: tbb4py in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2022.3.0)
   Requirement already satisfied: mkl-service in 
   /usr/local/lib/python3.11/dist-packages (from 
   numpy->connected-components-3d) (2.4.1)
   Requirement already satisfied: 
   onemkl-license==2025.3.0 in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2025.3.0)
   Requirement already satisfied: 
   intel-openmp<2026,>=2024 in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2024.2.0)
   Requirement already satisfied: tbb==2022.* in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl->numpy->connected-components-3d) (2022.3.0)
   Requirement already satisfied: tcmlib==1.* in 
   /usr/local/lib/python3.11/dist-packages (from tb
   b==2022.*->mkl->numpy->connected-components-3d) 
   (1.4.0)
   Requirement already satisfied: 
   intel-cmplr-lib-rt in 
   /usr/local/lib/python3.11/dist-packages (from 
   mkl_umath->numpy->connected-components-3d) 
   (2024.2.0)
   Requirement already satisfied: 
   intel-cmplr-lib-ur==2024.2.0 in 
   /usr/local/lib/python3.11/dist-packages (from 
   intel-openmp<2026,>=2024->mkl->numpy->connected-
   components-3d) (2024.2.0)
   Note: you may need to restart the kernel to use 
   updated packages.
   import cc3d
   import cv2 # You can still import cv2 for other 
   operations
   P = load_tif_volume("/kaggle/working/prediction_
   volume.tif")
   Loading /kaggle/working/prediction_volume.tif 
   (320x320x320)...
   import cc3d

   C3D = cc3d.connected_components(
       P.astype(np.uint8),
       connectivity=26
   )
   np.unique(C3D)
   array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 
   10, 11, 12, 13, 14, 15, 16,
          17, 18, 19, 20], dtype=uint32)
   labels_out = cc3d.connected_components(P)

   # 'labels_out' is a new array where all 
   connected voxels have a unique ID.
   # You can then extract individual components:
   N = np.max(labels_out)
   print(N)
   20
   zslice = 140
   img = (labels_out == 7)[zslice]
   plt.imshow(img)
   <matplotlib.image.AxesImage at 0x7c82661f0450>

    
   Finding Normal To the flow of sheets
   import numpy as np
   from scipy import ndimage, signal
   from skimage.feature import structure_tensor


   def dominant_sheet_normal_2d(slice2d, sigma=2.0,
    thresh=0.5):
       mask = slice2d > thresh
       if mask.sum() < 100:
           raise ValueError("Not enough signal")

       Axx, Axy, Ayy = 
   structure_tensor(slice2d.astype(np.float32), 
   sigma=sigma)

       Jxx = Axx[mask].sum()
       Jxy = Axy[mask].sum()
       Jyy = Ayy[mask].sum()

       J = np.array([[Jxx, Jxy],
                     [Jxy, Jyy]], dtype=np.float64)

       vals, vecs = np.linalg.eigh(J)
       normal = vecs[:, np.argmax(vals)]
       normal /= np.linalg.norm(normal)
       return normal
   import matplotlib.pyplot as plt
   slice2d = vol2[160,:,:]*(gt2[160,:,:]!=2)
   flow = dominant_sheet_normal_2d(slice2d)  
   plt.imshow(slice2d, cmap='gray')
   cx, cy = slice2d.shape[0]//2, 
   slice2d.shape[1]//2
   plt.arrow(cy, cx, flow[1]*50, flow[0]*50, 
   color='red', width=2)
   plt.title("Dominant sheet flow direction")
   plt.show()

   print(flow)
   [-0.76123001 -0.64848197]
   Finding Seeds
   import numpy as np

   def cast_ray(img, start, normal, max_len=50, 
   ds=1.0):
       """
       Cast a ray from start along ±normal.

       Parameters
       ----------
       img : 2D ndarray (binary or prob)
       start : (r0, c0)
       normal : (ny, nx)  -- SHOULD be unit length
       max_len : maximum distance (pixels)
       ds : step size

       Returns
       -------
       samples : list of (r, c, value)
       """

       h, w = img.shape
       r0, c0 = start
       ny, nx = normal

       samples = []

       for sign in (-1, +1):
           t = 0.0
           while t <= max_len:
               r = int(round(r0 + sign * t * ny))
               c = int(round(c0 + sign * t * nx))

               if r < 0 or r >= h or c < 0 or c >= 
   w:
                   break

               samples.append((r, c, img[r, c]))
               t += ds

       return samples
   cnt = 0
   seeds = []
   start = (160,160)
   normal = flow
   ray = cast_ray(img , start, normal, max_len=160)
   last = ()
   for r, c, v in ray:
       if v == 1:
           cnt += 1
           last = (r,c)
       else:
           if cnt > 3:
               
   seeds.append((zslice,last[0],last[1]))
           cnt = 0
   fig, ax = plt.subplots()

   ax.imshow(img)

   # 5. Overlay the points using scatter plot
   # 'c' sets the color (e.g., red), 's' sets the 
   size of the points
   ax.scatter([x[2] for x in seeds], [y[1] for y in
    seeds], c='red', s=100, marker='o', 
   edgecolors='white', linewidths=1.5, 
   label='Points of Interest')
   <matplotlib.collections.PathCollection at 
   0x7c8266306710>

   Geodesic Vornoi
   credits -> hengchk23

   #geodesic Voronoi

   import numpy as np
   import math


   # import pyvista as pv
   # from matplotlib.colors import ListedColormap

   # def show_in_3d(data, is_label=True,  
   cmap="tab20", title=None):
   #     vol = data.astype(np.float32)  # image  
   #mask  predict overlay_3d
   #     vol = vol / vol.max()  # scale to [0, 1]
   #     #vol = vol ** 1.15

   #     # Wrap as a pyvista UniformGrid
   #     grid = pv.wrap(vol)

   #     # ----------------------------------------
   ------------------
   #     # 3. Wrap volume as PyVista grid and 
   attach label scalars
   #     if is_label:
   #         labels = data.astype(np.int32)
   #         grid["labels"] = 
   labels.flatten(order="F")  # PyVista expects 
   Fortran order
   #     else:
   #         pass

   #     if cmap=='my_color':
   #         my_color = 
   np.full((256,4),fill_value=64,dtype=np.uint8)
   #         my_color[0]   = [  0,   0,   0, 255]
   #         my_color[1]   = [255, 255,   0, 255]
   #         my_color[2]   = [255,   0, 255, 255]
   #         my_color[3]   = [  0, 255, 255, 255]
   #         my_color[4]   = [  0,   0, 255, 255]
   #         my_color[5]   = [  0, 255,   0, 255]
   #         my_color[6]   = [  0,   0,   0, 255]
   #         my_color[254] = [  0,   0, 255, 255]
   #         my_color[255] = [255,   0,   0, 255]
   #         cmap = ListedColormap(my_color/255)

   #     opacity = np.ones(255) * 0.5
   #     opacity[0] = 0.0
   #     opacity[254] = 1.0

       # surface = grid.extract_surface()  # 
   marching cubes surface
       # surface["label"] = 
   surface.point_data["values"]

       # ------------------------------------------
   ----------------
       # plotter = pv.Plotter(title=title)
       # if is_label:
       #     plotter = pv.Plotter(off_screen=True)
       #     plotter.add_volume(
       #         grid,
       #         shade=True,
       #         opacity=opacity,
       #         scalars="labels",
       #         cmap=cmap,
       #     )
           
       #     plotter.export_html("volume.html")

       # else:
       #     #not implemented
       #     pass
       # plotter.show()


   ################################################
   #############
   def chamfer_geodesic_voronoi_3d(mask, seeds):
       """
       mask: 3D bool array, True = 
   allowed/foreground, False = blocked
       seeds: list of (z,y,x) integer coords (must 
   lie in mask)

       Returns:
         dist: float32 array, inf outside mask
         lab : int32 array, -1 outside mask, 
   otherwise index of nearest seed
       """
       D, H, W = mask.shape
       INF = np.float32(1e9)

       dist = np.full((D, H, W), INF, 
   dtype=np.float32)
       lab  = np.full((D, H, W), -1,  
   dtype=np.int32)

       # init seeds
       for i, (z, y, x) in enumerate(seeds):
           if not mask[z, y, x]:
               raise ValueError(f"Seed {i} at 
   {(z,y,x)} is outside mask.")
           dist[z, y, x] = 0.0
           lab[z, y, x] = i

       # 26-neighborhood offsets + chamfer costs
       # axial: 1, face-diagonal: sqrt(2), 
   body-diagonal: sqrt(3)
       nbrs = []
       for dz in (-1, 0, 1):
           for dy in (-1, 0, 1):
               for dx in (-1, 0, 1):
                   if dz == 0 and dy == 0 and dx ==
    0:
                       continue
                   k = abs(dz) + abs(dy) + abs(dx)
                   if k == 1:
                       w = 1.0
                   elif k == 2:
                       w = math.sqrt(2.0)
                   else:
                       w = math.sqrt(3.0)
                   nbrs.append((dz, dy, dx, 
   np.float32(w)))

       # Split into forward/backward neighbor sets 
   based on scan order.
       # Forward scan order: z increasing, then y, 
   then x.
       # So "already visited" neighbors are those 
   lexicographically smaller:
       # (dz < 0) or (dz==0 and dy < 0) or (dz==0 
   and dy==0 and dx < 0)
       fwd = [(dz,dy,dx,w) for (dz,dy,dx,w) in nbrs
              if (dz < 0) or (dz == 0 and dy < 0) 
   or (dz == 0 and dy == 0 and dx < 0)]
       bwd = [(dz,dy,dx,w) for (dz,dy,dx,w) in nbrs
              if (dz > 0) or (dz == 0 and dy > 0) 
   or (dz == 0 and dy == 0 and dx > 0)]

       # One relaxation pass
       def relax(scan_z, scan_y, scan_x, 
   neigh_list):
           for z in scan_z:
               for y in scan_y:
                   for x in scan_x:
                       if not mask[z, y, x]:
                           continue
                       best_d = dist[z, y, x]
                       best_l = lab[z, y, x]

                       for dz, dy, dx, w in 
   neigh_list:
                           zz, yy, xx = z + dz, y +
    dy, x + dx
                           if 0 <= zz < D and 0 <= 
   yy < H and 0 <= xx < W and mask[zz, yy, xx]:
                               cand = dist[zz, yy, 
   xx] + w
                               if cand < best_d:
                                   best_d = cand
                                   best_l = lab[zz,
    yy, xx]

                       dist[z, y, x] = best_d
                       lab[z, y, x]  = best_l

       # Two-pass chamfer propagation
       relax(range(D), range(H), range(W), fwd)    
                # forward pass
       relax(range(D-1, -1, -1), range(H-1, -1, 
   -1), range(W-1, -1, -1), bwd)  # backward pass

       return dist, lab
   %%time
   gg = chamfer_geodesic_voronoi_3d(labels_out == 
   7,seeds)
   CPU times: user 36.8 s, sys: 48.5 ms, total: 
   36.8 s
   Wall time: 36.9 s
   plt.imshow(gg[1][zslice])
   <matplotlib.image.AxesImage at 0x7c82523bf410>

   plt.imshow(pred1[zslice])
   <matplotlib.image.AxesImage at 0x7c825251cbd0>

   Euclidean distance based merge removal
   def euclidean_based(mask, seeds):
       """
       mask: 3D bool array, True = 
   allowed/foreground, False = blocked
       seeds: list of (z,y,x) integer coords (must 
   lie in mask)

       Returns:
         dist: float32 array, inf outside mask
         lab : int32 array, -1 outside mask, 
   otherwise index of nearest seed
       """
       D, H, W = mask.shape
       INF = np.float32(1e9)

       dist = np.full((D, H, W), INF, 
   dtype=np.float32)
       lab  = np.full((D, H, W), -1,  
   dtype=np.int32)

       # sanity check seeds
       for i, (z, y, x) in enumerate(seeds):
           if not mask[z, y, x]:
               raise ValueError(f"Seed {i} at 
   {(z,y,x)} is outside mask.")

       # pre-pack seeds for speed
       seeds_arr = np.array(seeds, dtype=np.int32) 
    # shape (N,3)

       for z in range(D):
           for y in range(H):
               for x in range(W):
                   if not mask[z, y, x]:
                       continue

                   best_d = INF
                   best_l = -1

                   for i, (sz, sy, sx) in 
   enumerate(seeds_arr):
                       dz = z - sz
                       dy = y - sy
                       dx = x - sx
                       d = math.sqrt(dz*dz + dy*dy 
   + dx*dx)

                       if d < best_d:
                           best_d = d
                           best_l = i

                   dist[z, y, x] = best_d
                   lab[z, y, x]  = best_l

       return dist, lab
   %%time
   gg2 = eulcidian_distance(labels_out == 7,seeds)
   CPU times: user 55.4 s, sys: 94.5 ms, total: 
   55.5 s
   Wall time: 55.8 s
   plt.imshow(gg2[1][zslice])
   <matplotlib.image.AxesImage at 0x7c8252104b50>

   Find number of layers in the prediction
   simply load the volume, and pass in the function
    given below to get the numnber of layers, make 
   sure to not have sparse thin broken predictions,
    it will work even with merges and thick but 
   sometimes not otherwise.

   # ==============================================
   ==============
   # Ray-box intersection (unchanged)
   # ==============================================
   ==============

   def get_ray_bounds(y0, x0, dy, dx, Y, X):
       t_min = -np.inf
       t_max = np.inf

       if abs(dy) < 1e-9:
           if not (0 <= y0 < Y):
               return None
       else:
           t1 = (0 - y0) / dy
           t2 = (Y - 1 - y0) / dy
           t_min = max(t_min, min(t1, t2))
           t_max = min(t_max, max(t1, t2))

       if abs(dx) < 1e-9:
           if not (0 <= x0 < X):
               return None
       else:
           t1 = (0 - x0) / dx
           t2 = (X - 1 - x0) / dx
           t_min = max(t_min, min(t1, t2))
           t_max = min(t_max, max(t1, t2))

       if t_min > t_max:
           return None

       return t_min, t_max


   # ==============================================
   ==============
   # Single-slice ray test (segmentation only)
   # ==============================================
   ==============

   def count_layers_global_perpendicular_rays(
       volume,
       z0,
       n_rays=300,
       step=0.5,
       thresh=0.5,
       min_prominence=0.01,
       seed=0,
   ):
       rng = np.random.default_rng(seed)

       Z, Y, X = volume.shape
       slice2d = volume[z0]

       try:
           dy, dx = 
   dominant_sheet_normal_2d(slice2d, sigma=1.0, 
   thresh=thresh)
       except ValueError:
           return []

       mask = slice2d > thresh
       coords = np.argwhere(mask)
       if len(coords) == 0:
           return []

       counts = []
       random_indices = rng.integers(len(coords), 
   size=n_rays)

       for idx in random_indices:
           y0, x0 = coords[idx]

           bounds = get_ray_bounds(y0, x0, dy, dx, 
   Y, X)
           if bounds is None:
               continue

           t_start, t_end = bounds
           t_vals = np.arange(t_start, t_end, step)

           if len(t_vals) < 2:
               continue

           ys = y0 + t_vals * dy
           xs = x0 + t_vals * dx
           zs = np.full_like(t_vals, z0)

           sample_coords = np.stack([zs, ys, xs])

           profile = ndimage.map_coordinates(
               volume,
               sample_coords,
               order=1,
               mode="constant",
               cval=0.0,
           )

           peaks, _ = signal.find_peaks(
               profile,
               height=thresh,
               prominence=min_prominence,
           )

           if len(peaks) > 0:
               counts.append(len(peaks))

       return counts


   # ==============================================
   ==============
   # Multi-slice aggregation (FINAL ENTRY POINT)
   # ==============================================
   ==============

   def count_layers_multislice_segmentation(
       volume,
       n_slices=20,
       n_rays_per_slice=300,
       step=0.5,
       thresh=0.5,
       min_prominence=0.01,
       seed=0,
   ):
       rng = np.random.default_rng(seed)
       Z, _, _ = volume.shape

       z_choices = rng.choice(
           np.arange(5, Z - 5),
           size=min(n_slices, Z - 10),
           replace=False,
       )

       all_counts = []

       for z0 in z_choices:
           counts = 
   count_layers_global_perpendicular_rays(
               volume=volume,
               z0=z0,
               n_rays=n_rays_per_slice,
               step=step,
               thresh=thresh,
               min_prominence=min_prominence,
               seed=int(rng.integers(1e9)),
           )
           all_counts.extend(counts)

       return all_counts
   pred1 = load_tif_volume("/kaggle/working/predict
   ion_volume.tif")
   Loading /kaggle/working/prediction_volume.tif 
   (320x320x320)...
   %%time
   counts = count_layers_multislice_segmentation(
       pred1,
       n_slices=100,
       n_rays_per_slice=50,
       thresh=0.6,
       
   )

   hist = np.bincount(counts)
   K = hist.argmax()

   print("Histogram:", hist)
   print("Predicted number of sheets:", K)
   Histogram: [   0   13   20   58   50   88   91  
   102  104  128  164  140  211  155
     235  192  271  310  432  579 1456  199    2]
   Predicted number of sheets: 20
   CPU times: user 2.28 s, sys: 6.87 ms, total: 
   2.29 s
   Wall time: 2.29 s
    
    

    
    
   pred1[seeds[0]]
   255
   seeds
   [(155, 130, 124), (155, 123, 117)]
   flow
   array([-0.76123001, -0.64848197])
    
   SDF
   import numpy as np
   from scipy import ndimage
   # shape: (D, H, W)
   # foreground (inside surface) = 1
   # background (outside) = 0
   def signed_distance_transform(mask):
       """
       Computes signed distance field for a 3D 
   binary mask.

       Parameters
       ----------
       mask : np.ndarray (D, H, W), binary
           1 = inside object
           0 = outside object

       Returns
       -------
       sdf : np.ndarray (D, H, W), float
           Negative inside, positive outside, 0 on 
   boundary
       """
       # Distance to background (outside)
       dist_out = 
   ndimage.distance_transform_edt(mask == 0)

       # Distance to foreground (inside)
       dist_in = 
   ndimage.distance_transform_edt(mask == 1)

       # Signed distance
       sdf = dist_out - dist_in

       return sdf
   sdfpred1 = signed_distance_transform(pred1)
   plt.imshow(sdfpred1[zslice]) 1.Background
   For discussion, refer to: 
   https://www.kaggle.com/competitions/vesuvius-cha
   llenge-surface-detection/discussion/664320

   image.png

   2.Code and Usage
   #pip and import
   try:
       #import FastGeodis
       import cc3d
       import dijkstra3d
   except:
       !pip install dijkstra3d
       !pip install connected-components-3d

   # it is tiring to transfer local code to kaggle 
   public notebook ... 
   # kaggle or someone could provide an AI agent 
   for this



   import math
   import numpy as np
   import torch

   import sys
   sys.path.append('/kaggle/input/vesuvius-surface-
   marching-ants')
   from process_helper import *


   # a very slow replacement for 3d pyvista surface
    viewer

   import matplotlib.pyplot as plt
   from mpl_toolkits.mplot3d import Axes3D 
    
    
   def show_in_3d(data, cmap="tab20", title=None, 
   elev=30, azim=120):
       vol = data[::2,::2,::2] # already 
   thresholded and labelled 
       #too slow so we subsmple
       
       # boolean mask of voxels to draw
       #vol = vol[:10]
       max_label = vol.max()

       # auto generate colors
       color = plt.cm.tab20(np.linspace(0, 1, 
   max_label+1))

       fig = plt.figure(figsize=(6, 6))
       ax = fig.add_subplot(111, projection="3d")

       facecolors = np.zeros(vol.shape + (4,), 
   dtype=float)
       for label in range(1,max_label+1):
           filled = vol==label
           facecolors[filled, :4] = color[label-1] 
      # RGBA tuple
           facecolors[filled,  3] = 0.6

       
       ax.voxels(vol!=0, facecolors=facecolors, 
   edgecolor='none')
       ax.view_init(elev=elev, azim=azim)
       ax.set_box_aspect([s for s in vol.shape])  #
    equal aspect
       ax.set_xlabel('x')
       ax.set_ylabel('y')
       ax.set_zlabel('z')
       plt.tight_layout()
       plt.show()
   Collecting dijkstra3d
     Downloading 
   dijkstra3d-1.15.2-cp312-cp312-manylinux_2_24_x86
   _64.manylinux_2_28_x86_64.whl.metadata (15 kB)
   Downloading dijkstra3d-1.15.2-cp312-cp312-manyli
   nux_2_24_x86_64.manylinux_2_28_x86_64.whl (3.4 
   MB)
      ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 
   3.4/3.4 MB 35.5 MB/s eta 0:00:00
   Installing collected packages: dijkstra3d
   Successfully installed dijkstra3d-1.15.2
   Collecting connected-components-3d
     Downloading connected_components_3d-3.26.1-cp3
   12-cp312-manylinux_2_24_x86_64.manylinux_2_28_x8
   6_64.whl.metadata (32 kB)
   Requirement already satisfied: numpy in 
   /usr/local/lib/python3.12/dist-packages (from 
   connected-components-3d) (2.0.2)
   Downloading 
   connected_components_3d-3.26.1-cp312-cp312-manyl
   inux_2_24_x86_64.manylinux_2_28_x86_64.whl (4.7 
   MB)
      ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 
   4.7/4.7 MB 42.6 MB/s eta 0:00:00
   Installing collected packages: 
   connected-components-3d
   Successfully installed 
   connected-components-3d-3.26.1
   import pyvista failed !!!!!!!
   show_in_3d() default to null
   #main iterative split function
   dump_dir='/kaggle/input/vesuvius-surface-marchin
   g-ants/dump'

   SPLIT_ALL_MAX_DEPTH=50
   def split_all_surface(problem, result, depth=0, 
   max_depth=SPLIT_ALL_MAX_DEPTH):
       def collecting_and_return():
           #show_in_3d(problem, cmap='my_color', 
   title='solved problem')
           result.append(problem)
           return
       #------------------------------

       print('spliting at depth', depth)
       if depth >= max_depth:
           return collecting_and_return()

       is_multi_surface, found = 
   find_different_surface_seed(
           problem,
           iou_threshold=RAYCAST_IOU,
       )
       if not is_multi_surface:
           return  collecting_and_return()

       print('is_multi_surface', is_multi_surface)
       print('found:')
       print('\tz:', found['z'])
       print('\tpoint1_yx:', 
   len(found['point1_yx']))
       print('\tpoint2_yx:', 
   len(found['point2_yx']))

       point1_zyx = add_z(found['point1_yx'], 
   found['z'][2])
       point2_zyx = add_z(found['point2_yx'], 
   found['z'][2])
       s, solved = split_problem_to_two(
           problem,
           point1_zyx,
           point2_zyx,
           is_dilate=True
       )
       if not s:
           return  collecting_and_return()

       split_all_surface(solved==1, result, depth +
    1, max_depth)
       split_all_surface(solved==2, result, depth +
    1, max_depth)

       
   #example usage
   def do_demo(
       id, problem_id
   ):

       #id = 63469416 #11630450
       npz = np.load(f'{dump_dir}/{id}-out.npz')
       prob = npz['arr_0']   #unet voxel label 
   results
       trurth = npz['arr_1'] #ground truth
       ignore = npz['arr_2'] #unlabelled region: 
   true/false
       print('prob', prob.shape)
       
       prob1= prob.copy()
       prob1[ignore]=0  #for simplicity we ignore 
   unlabelled region

       
       thresh1 = prob1>0.3
       cc1 = cc3d.connected_components(thresh1)
       stats1 = cc3d.statistics(cc1)
       print('stats1', stats1['voxel_counts'])
       
       print('cc1.max()', cc1.max())
       #show_in_3d(cc1,cmap='my_color',title='cc1')
       
       ############################################
   #################
       i = problem_id# specific problem
       
       (zs, ys, xs) = stats1['bounding_boxes'][i]
       z1, z2 = zs.start, zs.stop
       y1, y2 = ys.start, ys.stop
       x1, x2 = xs.start, xs.stop
       print('z1, z2', z1, z2)
       
       problem = (cc1==i)[z1:z2, y1:y2, x1:x2]
       show_in_3d(problem,cmap='my_color',title='pr
   oblem')
       
    
       solved = []
       split_all_surface(problem, solved, depth=0, 
   max_depth=50)
       
       print('')
       print('*************************************
   ***************')
       print('split_all_surface', len(solved))
       
       overlay3d=np.zeros_like(problem, 
   dtype=np.uint8)
       for i,s in enumerate(solved):
           print('adding:',i, s.sum())
           overlay3d[s!=0]=i+1

           #show one by one
           #show_in_3d(s.astype(np.uint8)*(i+1), 
   cmap='my_color', title='s')
       
       #show all
       show_in_3d(overlay3d, cmap='my_color', 
   title='solved', elev=30, azim=120)
       show_in_3d(overlay3d, cmap='my_color', 
   title='solved', elev=60, azim=120)


   #results are from a better-trained UNET model: 
   #   https://www.kaggle.com/code/hengck23/demo-li
   mit-of-good-unet-pixel-predict

   #this is a simple case where 3 surfaces are 
   stuck together
   id = 11630450
   problem_i =4

   do_demo(id, problem_i)
   prob (160, 160, 160)
   stats1 [3959805   39203   31293   24208   37367 
      3804     313       4       1
          2]
   cc1.max() 9
   z1, z2 2 158

   spliting at depth 0
   found num 3
   	raycast iou: 1 2 0.6728971899729235
   is_multi_surface True
   found:
   	z: (np.int64(0), np.int64(22), np.int64(11))
   	point1_yx: 140
   	point2_yx: 102
   cnt 0 [64 64 64 64 64]
   cnt 1 [64 64 64 56 48]
   cnt 2 [64 64 64 64 64]
   cnt 3 [64 64 64 64 64]
   spliting at depth 1
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 4
   	raycast iou: 1 2 0.014084506843880186
   	raycast iou: 1 3 0.0
   	raycast iou: 2 3 0.4074073923182447
   is_multi_surface True
   found:
   	z: (np.int64(111), np.int64(133), np.int64(122))
   	point1_yx: 21
   	point2_yx: 21
   cnt 0 [64 64 59 40 34]
   cnt 1 [64 64 64 48 48]
   spliting at depth 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 3
   	raycast iou: 1 2 0.014084506843880186
   found num 2
   spliting at depth 2
   found num 2
   spliting at depth 1
   found num 2
   found num 3
   	raycast iou: 1 2 0.689189179875822
   is_multi_surface True
   found:
   	z: (np.int64(22), np.int64(44), np.int64(33))
   	point1_yx: 103
   	point2_yx: 61
   cnt 0 [64 64 64 64 64]
   cnt 1 [64 64 64 64 64]
   cnt 2 [64 64 43 38 38]
   cnt 3 [42 42 39 39 39]
   cnt 4 [64 64 64 64 64]
   cnt 5 [64 64 64 64 64]
   cnt 6 [64 64 64 64 64]
   spliting at depth 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   spliting at depth 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2
   found num 2

   ************************************************
   ****
   split_all_surface 4
   adding: 0 18369
   adding: 1 380
   adding: 2 11260
   adding: 3 6731


   2.to be updated ...
   others axamples
   how to adjust parameters
   limitations 仔细思考 请先分析一下这两个工作 
   提到了哪些方法？ 你认为哪些很有希望？ 仔细想