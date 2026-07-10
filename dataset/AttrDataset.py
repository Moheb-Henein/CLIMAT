import os
import pickle


import torch.utils.data as data
from PIL import Image
import random
import torchvision.transforms as T

class MultiModalAttrDataset(data.Dataset):

    def __init__(self, split, args, transform=None, target_transform=None, testing = False, known_labels = 0):

        assert args.dataset in ['PA100k', 'RAPV1','RAPV2','PETA','WIDER','RAPzs','PETAzs','UPAR','YCJC','MLW','transient'], \
            f'dataset name {args.dataset} is not exist,The legal name is PA100k,RAPV1,RAPV2,PETA,WIDER'
        # print(os.getcwd())
        print(args.dataset)
        dataset_dir='dataset/' #Set this to the directory where the dataset is located
        if args.dataset == 'transient':
            dataset_info = pickle.load(open(dataset_dir+f'/{args.dataset}/'+f'{args.dataset}_reg.pkl','rb+'))
        elif args.dataset=='MLW':
            dataset_info = pickle.load(open(dataset_dir+f'/{args.dataset}/'+'mlw.pkl','rb+'))
        elif args.dataset!='RAPzs' and args.dataset!='PETAzs':
            dataset_info = pickle.load(open(dataset_dir+args.dataset+"/pad.pkl", 'rb+'))
        elif args.dataset=='RAPzs':
            dataset_info = pickle.load(open(dataset_dir+'RAPV2'+"/dataset_zs_pad.pkl", 'rb+'))
        elif args.dataset=='PETAzs':
            dataset_info = pickle.load(open(dataset_dir+'PETA'+"/dataset_zs_pad.pkl", 'rb+'))   
        print(dataset_info.attributes)
        #dataset_info = pickle.load(open('/data/jinjiandong/datasets/yichangjiance/pad.pkl', 'rb+'))

        img_id = dataset_info.image_name
        # print(img_id.shape)
        attr_label = dataset_info.label

        assert split in dataset_info.partition.keys(), f'split {split} is not exist'

        self.dataset = args.dataset
        self.transform = transform
        self.target_transform = target_transform

        self.root_path = dataset_info.root

        self.attr_id = dataset_info.attributes
        self.attr_num = len(self.attr_id)
        self.attributes=dataset_info.attributes
        
        self.img_idx = dataset_info.partition[split]
        # print(self.img_idx)
        if isinstance(self.img_idx, list):
            # print(self.img_idx)
            self.img_idx = self.img_idx[0]
        self.img_num = self.img_idx.shape[0]
        self.img_id = [img_id[i] for i in self.img_idx]

        self.label = attr_label[self.img_idx]
        self.label_all = self.label
        self.testing = testing
        self.known_labels = known_labels
        if args.dataset == 'transient':
            self.stationary_idx = dataset_info.stationary_idx[self.img_idx]
        self.attr_name = dataset_info.attr_name
    def __getitem__(self, index):
        imgname, gt_label = self.img_id[index], self.label[index]
        
        imgpath = os.path.join(self.root_path, imgname)
        img_pil = Image.open(imgpath)
        
        # Mask sky region
        # sky_mask = imgname.split('.')[0]+"_mask.png"
        # sky_pil = Image.open(os.path.join(self.root_path, sky_mask)).convert('L')
        # img_pil = img_pil.convert('RGB')
        # img_pil_np = np.array(img_pil)
        # sky_mask_np = np.array(sky_pil)
        # img_pil_np[sky_mask_np==1] = 0  # Set sky region to black
        # img_pil = Image.fromarray(img_pil_np)

        # img=cv2.imread(imgpath)#112*410,#1108
        # heigth,width = img.shape[0],img.shape[1]   #获取图片的长和宽#255,104
        # n = heigth/224
        # #等比例缩小图片
        # new_heigth = heigth/n 
        # new_width = width/n
        # a,b,c=0,0,0
        # if (new_heigth <=224) and (new_width <=224):
        #     img = cv2.resize(img, (int(new_width), int(new_heigth)))
        #     a = int((224 - new_heigth) / 2)
        #     b = int((224 - new_width) / 2)
        #     change_width=a*2+img.shape[0]
        #     if(change_width<224): 
        #         c=a+224-change_width
        #     elif (change_width==224): 
        #         c=a
        #     else : 
        #         c=a-224+change_width
        #     #cv2.imwrite("saved_image_file\\"+str(1)+".jpg", cv2.copyMakeBorder(img, c,a, b, b, cv2.BORDER_CONSTANT, value=[255, 255, 255]))
        #     #打印保存成功
        #     #print("save {}.jpg successful !".format(1))
        # img_pil=Image.fromarray(cv2.cvtColor(cv2.copyMakeBorder(img, c,a, b, b, cv2.BORDER_CONSTANT, value=[0, 0, 0]), cv2.COLOR_BGR2RGB))
        
        if self.transform is not None:
            padding = get_square_padding(img_pil)
            # print(img_pil.size, padding)
            img_pil = T.Pad(padding, fill = 0, padding_mode = 'constant')(img_pil)
            # print(img_pil.size)
            img_pil = self.transform(img_pil)

        # gt_label = gt_label.astype(np.float32)
        # unk_mask_indices = get_unk_mask_indices(self.attr_num,self.testing,self.known_labels,img_pil)
        # mask = torch.tensor(gt_label.copy())
        # mask.scatter_(0,torch.Tensor(unk_mask_indices).long() , -1)
        # print(gt_label,mask)
        if self.target_transform is not None:
            gt_label = self.transform(gt_label)
        # print(mask.size)
        # if self.dataset == 'transient':
        #     img_stationary = self.stationary_idx[index]
        #     return img_pil, gt_label, imgname, img_stationary
        return img_pil, gt_label, imgname
    
    def load_image_by_name(self, imgname):
        imgpath = os.path.join(self.root_path, imgname)
        img_pil = Image.open(imgpath).convert("RGB")
        # if self.transform is not None:
        #     img_pil = self.transform(img_pil)
        return img_pil

    def __len__(self):
        return len(self.img_id)

def get_square_padding(image):
    w, h = image.size
    max_wh = max(w, h)
    
    # Calculate total padding needed
    pad_left = (max_wh - w) // 2
    pad_top = (max_wh - h) // 2
    
    # Handle odd dimensions by adding remainder to right/bottom
    pad_right = max_wh - w - pad_left
    pad_bottom = max_wh - h - pad_top
    
    return (pad_left, pad_top, pad_right, pad_bottom)

def get_transform(args):
    height = args.height
    width = args.width
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = T.Compose([
        # Resize the image to a size where the shorter side is 224
        # T.RandomCrop((args.crop_size, args.crop_size)),
        # if padding is not None:
        # T.Pad(padding, fill = 0, padding_mode = 'constant'),
        T.Resize((256, 256)),
        # T.RandomRotation((-5,5)),

        # Center-crop the image to 224x224. This is a common practice
        # and is often used in models like ResNet and VGG.
        # T.CenterCrop(size=(height, width)),
        # T.Pad(10),
        
        T.RandomCrop((height, width)),
        # T.Resize(height),
        # T.CenterCrop(size=(height, width)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.RandomErasing(p=0.5, scale=(0.10, 0.25), ratio=(0.3, 3.3), value =0),

        normalize,
    ])

    valid_transform = T.Compose([
        # T.RandomCrop((height, width)),
        # T.Resize(args.crop_size),
         T.Resize((height, width)),
        # T.CenterCrop(size=(height, width)),
        # T.CenterCrop(args.crop_size),
        # T.Resize(height),
        T.ToTensor(),
        normalize
    ])

    return train_transform, valid_transform

def get_unk_mask_indices(num_labels,testing,known_labels,image):
    if testing:
        # for consistency across epochs and experiments, seed using hashed image array 
        # random.seed(hashlib.sha1(np.array(image)).hexdigest())
        unk_mask_indices = random.sample(range(num_labels), (num_labels-int(known_labels)))
        # print(unk_mask_indices)
    else:
        # sample random number of known labels during training
        # if known_labels>0:
        random.seed()
        num_known = random.randint(int(num_labels*0.72),int(num_labels*0.86))
        # else:
        #     num_known = 0

        unk_mask_indices = random.sample(range(num_labels), (num_labels-num_known))
        # print(unk_mask_indices)
    return unk_mask_indices