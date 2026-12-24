import os
import pickle
import random
import torch
import torch.utils.data as data
from PIL import Image
import torchvision.transforms as T


class RandomWidthSquareCrop:
    """
    Crops an image and resizes it to target dimensions (default 224x224).
    - Landscape / Square: Keeps full height (h) and randomly crops along the width.
    - Portrait: Keeps the full image.
    """
    def __init__(self, height=224, width=224):
        self.target_height = height
        self.target_width = width

    def __call__(self, img):
        w, h = img.size
        
        if w == h:
            img = T.RandomCrop((self.target_height, self.target_width))(img)
        elif w > h:
            crop_w = h
            max_left = w - crop_w
            left = random.randint(0, max_left) if max_left > 0 else 0
            img = img.crop((left, 0, left + crop_w, h))
        else:
            # Portrait: Keep full image
            pass 
        return img

class CenterWidthSquareCrop:
    """Deterministically crops a square region (H x H) from the center of the width axis."""
    def __call__(self, img):
        w, h = img.size
        if w < h:
            return img
        crop_size = h
        left = (w - crop_size) // 2
        return img.crop((left, 0, left + crop_size, h))


class MultiModalAttrDataset(data.Dataset):
    def __init__(self, split, args, transform=None, target_transform=None, testing=False, known_labels=0, fold_idx=0):
        """
        Parameters:
        -----------
        split : str
            Dataset split ('train', 'val', 'test', 'trainval')
        args : object
            Configuration arguments containing dataset name, dimensions, etc.
        transform : callable, optional
            Transform to apply to the image.
        target_transform : callable, optional
            Transform to apply to the label.
        testing : bool
            Whether in testing mode.
        known_labels : int
            Number of known labels for partial-label settings.
        fold_idx : int
            The fold index (0 to N-1) to use when K-Fold cross-validation is active.
        """
        legal_datasets = ['PA100k', 'RAPV1', 'RAPV2', 'PETA', 'WIDER', 'RAPzs', 'PETAzs', 'UPAR', 'YCJC', 'MLW', 'transient']
        assert args.dataset in legal_datasets, f'dataset name {args.dataset} does not exist. Legal names: {legal_datasets}'
        
        print(f"Loading dataset: {args.dataset} (Split: {split}, Fold: {fold_idx})")
        dataset_dir = 'dataset/' 
        
        if args.dataset == 'transient':
            legacy_path = os.path.join(dataset_dir, args.dataset, f'{args.dataset}_reg.pkl')   
            dataset_info = pickle.load(open(legacy_path, 'rb+'))

        elif args.dataset == 'MLW':
            legacy_path = os.path.join(dataset_dir, args.dataset, 'mlw.pkl')
            
            dataset_info = pickle.load(open(legacy_path, 'rb+'))
        elif args.dataset != 'RAPzs' and args.dataset != 'PETAzs':
            dataset_info = pickle.load(open(os.path.join(dataset_dir, args.dataset, "pad.pkl"), 'rb+'))
        elif args.dataset == 'RAPzs':
            dataset_info = pickle.load(open(os.path.join(dataset_dir, 'RAPV2', "dataset_zs_pad.pkl"), 'rb+'))
        elif args.dataset == 'PETAzs':
            dataset_info = pickle.load(open(os.path.join(dataset_dir, 'PETA', "dataset_zs_pad.pkl"), 'rb+')) 

        print("Attributes:", dataset_info.attributes)

        img_id = dataset_info.image_name
        attr_label = dataset_info.label

        # Handle partition extraction supporting both K-Fold structures and static legacy splits
        if hasattr(dataset_info.partition, 'folds') and split in ['train', 'val']:
            self.img_idx = dataset_info.partition.folds[fold_idx][split]
        elif split in dataset_info.partition.keys():
            self.img_idx = dataset_info.partition[split]
        else:
            raise ValueError(f"Split '{split}' not found in dataset partitions for fold {fold_idx}.")

        if isinstance(self.img_idx, list):
            self.img_idx = self.img_idx[0]
            
        self.img_num = len(self.img_idx)
        self.img_id = [img_id[i] for i in self.img_idx]

        self.label = attr_label[self.img_idx]
        self.label_all = self.label
        self.testing = testing
        self.known_labels = known_labels
        self.transform = transform
        self.target_transform = target_transform
        # --- Compute pos_weights automatically for the training fold split ---
        if split in ['train','trainval']:
            targets_tensor = torch.tensor(self.label, dtype=torch.float32)
            pos_counts = (targets_tensor >= 0.5).sum(dim=0).float()
            neg_counts = (targets_tensor < 0.5).sum(dim=0).float()
            
            # Prevent division by zero for classes with 0 positives
            pos_counts = torch.clamp(pos_counts, min=1.0)
            
            # Inverse frequency weighting
            self.pos_weights = neg_counts / pos_counts 
            print(f"Computed pos_weights for {split} split: {self.pos_weights}")  
        else:
            self.pos_weights = None

        if args.dataset == 'transient':
            self.stationary_idx = dataset_info.stationary_idx[self.img_idx]
            
        self.attr_id = dataset_info.attributes
        self.attr_num = len(self.attr_id)
        self.attributes = dataset_info.attributes
        self.attr_name = getattr(dataset_info, 'attr_name', self.attributes)
        self.root_path = dataset_info.root
        self.dataset = args.dataset
        self.split = split
    def __getitem__(self, index):
        imgname = self.img_id[index]
        gt_label = self.label[index]
        
        imgpath = os.path.join(self.root_path if hasattr(self, 'root_path') else 'dataset/MLW/imgs', imgname)
        # Fallback root path lookup if attribute is missing
        if not hasattr(self, 'root_path'):
            self.root_path = 'dataset/MLW/imgs'
            imgpath = os.path.join(self.root_path, imgname)

        img_pil = Image.open(imgpath).convert('RGB')
        if self.target_transform is not None:
            gt_label = self.target_transform(gt_label)

        if self.dataset == 'transient':
            if self.split in ['val', 'test']:
                pil_crops = get_aspect_preserving_crops(img_pil, target_size=224)
    
                # Apply self.transform (which includes T.ToTensor() and Normalize) to each PIL crop, then stack
                crops = torch.stack([self.transform(crop) for crop in pil_crops], dim=0)
                
                return crops, gt_label, imgname
        if self.transform is not None:
            img_pil = self.transform(img_pil)

       

        return img_pil, gt_label, imgname
    
    def load_image_by_name(self, imgname):
        imgpath = os.path.join(self.root_path, imgname)
        img_pil = Image.open(imgpath).convert("RGB")
        return img_pil

    def __len__(self):
        return len(self.img_id)


def get_square_padding(image):
    w, h = image.size
    max_wh = max(w, h)
    pad_left = (max_wh - w) // 2
    pad_top = (max_wh - h) // 2
    pad_right = max_wh - w - pad_left
    pad_bottom = max_wh - h - pad_top
    return (pad_left, pad_top, pad_right, pad_bottom)


def get_transform(args):
    height = args.height
    width = args.width
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # Check if random erasing augmentation is requested
    if args.augmentation == 'random_erasing':
        train_transform = T.Compose([
            RandomWidthSquareCrop(height, width),            
            T.Resize((height, width)),           
            T.RandomHorizontalFlip(),    
            T.ToTensor(),
            T.RandomErasing(p=0.5, scale=(0.10, 0.25), ratio=(0.3, 3.3), value=0),
            normalize,
        ])
    else:
        train_transform = T.Compose([
            RandomWidthSquareCrop(height, width),            
            T.Resize((height, width)),           
            T.RandomHorizontalFlip(),    
            T.ToTensor(),
            normalize,
        ])
    if args.dataset == 'transient':
        valid_transform = T.Compose([
            T.ToTensor(),
            normalize
        ])
    else:
        valid_transform = T.Compose([
            T.Resize((height, width)),
            T.ToTensor(),
            normalize
        ])
    print(f"Using train transform: {train_transform}")
    print(f"Using valid transform: {valid_transform}")
    return train_transform, valid_transform


def get_unk_mask_indices(num_labels, testing, known_labels, image):
    if testing:
        unk_mask_indices = random.sample(range(num_labels), (num_labels - int(known_labels)))
    else:
        random.seed()
        num_known = random.randint(int(num_labels * 0.72), int(num_labels * 0.86))
        unk_mask_indices = random.sample(range(num_labels), (num_labels - num_known))
    return unk_mask_indices




# Resize to target_size height, then take left, center and right square crops.
def get_aspect_preserving_crops(image, target_size=384):
    w, h = image.size
    new_h = target_size
    new_width = int(w * (target_size / h))
    
    resized_img = image.resize((new_width, new_h))
    w_res, h_res = resized_img.size
    
    left = resized_img.crop((0, 0, target_size, target_size))
    center_x = (w_res - target_size) // 2
    center = resized_img.crop((center_x, 0, center_x + target_size, target_size))
    right = resized_img.crop((w_res - target_size, 0, w_res, target_size))
    
    return [left, center, right]