from torchvision import datasets, transforms


class ImageFolderDataset(datasets.ImageFolder):
    def __init__(self, root, image_size, split="train",):
        if split == "train":
            transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        elif split in ["val", "test"]:
            transform = transforms.Compose([
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            raise ValueError(f"split {split} not supported")

        super(ImageFolderDataset, self).__init__(root, transform)

    def __getitem__(self, index):
        path, _target = self.samples[index]
        sample = self.loader(path)
        sample = self.transform(sample)
        return {"jpg": sample}
