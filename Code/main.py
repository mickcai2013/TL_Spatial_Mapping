import os, random, numpy as np, tensorflow as tf
from option import args
from dataloader import load_and_scale_data
from config import var_in

os.environ["PYTHONHASHSEED"] = str(args.seed)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(args.seed)
np.random.seed(args.seed)
tf.random.set_seed(args.seed)

args.var_in = var_in
df = load_and_scale_data(os.path.join(args.dir_data, args.train_file),
                         args.var_in, depths=args.depths)

if args.type in ['train', 'all']:
    from model.backbone import build_backbone_model
    from trainer import Trainer
    t = Trainer(args, df, build_backbone_model)
    t.train()
    t.save()

if args.type in ['transfer', 'all']:
    from transfer.transfer import apply_transfer_multi
    df_transfer = load_and_scale_data(os.path.join(args.dir_data, args.transfer_file),
                                      args.var_in, depths=args.depths)
    df_pred = None if args.prediction_file.lower() == "none" else \
              load_and_scale_data(os.path.join(args.dir_data, args.prediction_file),
                                  args.var_in, depths=args.depths)
    apply_transfer_multi(args, df_transfer)