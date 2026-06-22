import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse
import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torch.optim import SGD, Adam
import yaml
from data_loaders import (
    MostRecentQuestionSkillDataset,
    MostEarlyQuestionSkillDataset,
    CounterDatasetWrapper,
)
from models.dkt import DKT
from models.sakt import SAKT
from models.dkvmn import DKVMN
from models.simplekt import simpleKT
from models.diskt import DisKT
from models.pakt import PAKT
from models.sparsekt import sparseKT
from train import model_train
from sklearn.model_selection import KFold
from datetime import datetime, timedelta
from utils.config import ConfigNode as CN
from utils.file_io import PathManager


def main(config, idx, cumulative_num=2, compare_path=None, folder_name=None, seed=508):
    accelerator = Accelerator()
    device = accelerator.device

    model_name = config.model_name
    dataset_path = config.dataset_path
    data_name = config.data_name
    if seed is None:
        seed = config.seed
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_config = config.train_config
    checkpoint_dir = config.checkpoint_dir

    if not os.path.isdir(checkpoint_dir):
        os.mkdir(checkpoint_dir)

    ckpt_path = os.path.join(checkpoint_dir, model_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    ckpt_path = os.path.join(ckpt_path, data_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    # initialization
    batch_size = train_config.batch_size
    eval_batch_size = train_config.eval_batch_size
    learning_rate = train_config.learning_rate
    optimizer = train_config.optimizer
    seq_len = train_config.seq_len

    # sequence stratage
    if train_config.sequence_option == "recent":  # the most recent N interactions
        dataset = MostRecentQuestionSkillDataset
    elif train_config.sequence_option == "early":  # the most early N interactions
        dataset = MostEarlyQuestionSkillDataset
    else:
        raise NotImplementedError("sequence option is not valid")

    # history record
    test_aucs, test_accs, test_rmses = [], [], []

    # set kfold
    kfold = KFold(n_splits=5, shuffle=True, random_state=seed)

    # prepare datafile
    df_path = os.path.join(os.path.join(dataset_path, data_name), "preprocessed_df.csv")
    df = pd.read_csv(df_path, sep="\t")

    # initialize data - prepare for padding
    print("skill_min", df["skill_id"].min())
    users = df["user_id"].unique()
    df["skill_id"] += 1  # zero for padding
    df["item_id"] += 1  # zero for padding
    num_skills = df["skill_id"].max() + 1
    num_questions = df["item_id"].max() + 1

    np.random.shuffle(users)

    print("MODEL", model_name)
    print(dataset)

    # fold loop
    for fold, (train_ids, test_ids) in enumerate(kfold.split(users)):
        if model_name == 'dkt':
            model_config = config.dkt_config
            model = DKT(num_skills, **model_config)
        elif model_name == 'sakt':
            model_config = config.sakt_config
            model = SAKT(num_skills, seq_len, **model_config)
        elif model_name == 'dkvmn':
            model_config = config.dkvmn_config
            model = DKVMN(num_skills, **model_config)
        elif model_name == 'simplekt':
            model_config = config.simplekt_config
            model = simpleKT(num_skills, num_questions, seq_len, **model_config)
        elif model_name == 'diskt':
            model_config = config.diskt_config
            model = DisKT(num_skills, num_questions, seq_len, **model_config)
        elif model_name == 'pakt':
            model_config = config.pakt_config
            model = PAKT(num_skills, num_questions, seq_len, **model_config)
        elif model_name == "sparsekt":
            model_config = config.sparsekt_config
            model = sparseKT(num_skills, num_questions, seq_len, **model_config)
        print("\n==model_config==")
        print(model_name)
        print(model_config)

        # shuffle students - for patterns may exist in nearest students
        train_users = users[train_ids]
        np.random.shuffle(train_users)
        offset = int(len(train_ids) * 0.9)  # train ratio, only train and validation

        valid_users = train_users[offset:]  # validation
        train_users = train_users[:offset]

        test_users = users[test_ids]

        # randomly assign students to datasets
        train_df = df[df["user_id"].isin(train_users)]
        valid_df = df[df["user_id"].isin(valid_users)]
        test_df = df[df["user_id"].isin(test_users)]

        # prepare datasets
        train_dataset = dataset(train_df, seq_len, num_skills, num_questions, cumulative_num)
        valid_dataset = dataset(valid_df, seq_len, num_skills, num_questions, cumulative_num)
        test_dataset = dataset(test_df, seq_len, num_skills, num_questions, cumulative_num)

        # data info output
        print("train_ids", len(train_users))
        print("valid_ids", len(valid_users))
        print("test_ids", len(test_users))

        # prepare dataloaders
        if model_name in ("diskt", "pakt"):
            train_loader = accelerator.prepare(
                DataLoader(
                    CounterDatasetWrapper(
                        train_dataset,
                        seq_len,
                    ),
                    batch_size=batch_size,
                )
            )

            valid_loader = accelerator.prepare(
                DataLoader(
                    CounterDatasetWrapper(
                        valid_dataset,
                        seq_len,
                    ),
                    batch_size=eval_batch_size,
                )
            )

            test_loader = accelerator.prepare(
                DataLoader(
                    CounterDatasetWrapper(
                        test_dataset,
                        seq_len,
                    ),
                    batch_size=eval_batch_size,
                )
            )
        else:
            train_loader = accelerator.prepare(
                DataLoader(train_dataset, batch_size=batch_size)
            )

            valid_loader = accelerator.prepare(
                DataLoader(valid_dataset, batch_size=eval_batch_size)
            )

            test_loader = accelerator.prepare(
                DataLoader(test_dataset, batch_size=eval_batch_size)
            )

        # set gpu training
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1:
            model = torch.nn.DataParallel(model).to(device)
        else:
            model = model.to(device)

        # set optimizer
        if optimizer == "sgd":
            opt = SGD(model.parameters(), learning_rate, momentum=0.9)
        elif optimizer == "adam":
            opt = Adam(model.parameters(), learning_rate, weight_decay=train_config.wl)

        model, opt = accelerator.prepare(model, opt)

        # train
        test_auc, test_acc, test_rmse = model_train(
            fold,
            model,
            accelerator,
            opt,
            train_loader,
            valid_loader,
            test_loader,
            config,
            n_gpu,
        )

        test_aucs.append(test_auc)
        test_accs.append(test_acc)
        test_rmses.append(test_rmse)

    test_auc = np.mean(test_aucs)
    test_auc_std = np.std(test_aucs)
    test_acc = np.mean(test_accs)
    test_acc_std = np.std(test_accs)
    test_rmse = np.mean(test_rmses)
    test_rmse_std = np.std(test_rmses)

    # record model time
    now = (datetime.now() + timedelta(hours=0)).strftime("%Y%m%d-%H%M%S")  # KST time

    if folder_name is not None:
        log_out_path = os.path.join("logs", "5-fold-cv", data_name, folder_name)
    else:
        log_out_path = os.path.join("logs", "5-fold-cv", data_name)
    os.makedirs(log_out_path, exist_ok=True)
    with open(os.path.join(log_out_path, "{}-{}-{}".format(idx, model_name, now)), "w") as f:
        f.write("AUC\tACC\tRMSE\tAUC_std\tACC_std\tRMSE_std\n")
        f.write("{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\n".format(test_auc, test_acc, test_rmse, test_auc_std, test_acc_std, test_rmse_std))
        f.write("AUC_ALL\n")
        f.write(",".join([str(auc) for auc in test_aucs])+"\n")
        f.write("ACC_ALL\n")
        f.write(",".join([str(acc) for acc in test_accs])+"\n")
        f.write("RMSE_ALL\n")
        f.write(",".join([str(rmse) for rmse in test_rmses])+"\n")
        f.write("-------------Parameters-------------\n")
        f.write("dataset: %s\n" % config.data_name)
        f.write("dropout rate: %.5f\n" % config.pakt_config.dropout)
        f.write("batch size: %d\n" % batch_size)
        f.write("learning_rate: %.5f\n" % learning_rate)
        f.write("seq_len: %d\n" % seq_len)
        f.write("embedding_size: %d\n" % config.pakt_config.embedding_size)
        f.write("hidden_size: %d\n" % config.pakt_config.d_ff)
        f.write("cumulative_num: %d\n" % cumulative_num)

    if compare_path == None:
        compare_path = os.path.join(log_out_path, f"{config.model_name}_{config.data_name}_compare.csv")
        with open(compare_path, "w") as f:
            f.write(
                "idx,dropout,batch size,learning rate,seq_len,embedding_size,hidden_size,cumulative_num,auc,acc,rmse,test_auc_std,test_acc_std,test_rmse_std\n")

    with open(compare_path, "a") as f:
        # dropout,batch size,learning rate,seq_len,embedding_size,hidden_size,auc,acc,rmse
        try:
            alpha = model.module.get_alpha().item()
        except:
            try:
                alpha = model.get_alpha().item()
            except:
                alpha = "-"

        f.write("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
        idx,
        alpha,
        config.pakt_config.dropout,
        batch_size,
        learning_rate,
        seq_len,
        config.pakt_config.embedding_size,
        config.pakt_config.d_ff,
        cumulative_num,
        test_auc,
        test_acc,
        test_rmse,
        test_auc_std,
        test_acc_std,
        test_rmse_std))
        

    print("\n5-fold CV Result")
    print("AUC\tACC\tRMSE\talpha")
    print("{:.5f}\t{:.5f}\t{:.5f}\t{}".format(test_auc, test_acc, test_rmse,alpha))
    return test_auc, test_acc, test_rmse


if __name__ == "__main__":
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="pakt",
        help="The name of the model to train. \
            The possible models are in [dkt, sakt, dkvmn, simplekt, diskt, pakt, sparsekt].",
    )
    parser.add_argument(
        "--data_name",
        type=str,
        default="spanish",
        help="The name of the dataset to use in training.",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.05, help="dropout probability"
    )
    parser.add_argument(
        "--batch_size", type=float, default=512, help="train batch size"
    )
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--optimizer", type=str, default="adam", help="optimizer")
    args = parser.parse_args()

    base_cfg_file = PathManager.open("configs/example.yaml", "r")
    base_cfg = yaml.safe_load(base_cfg_file)
    cfg = CN(base_cfg)
    cfg.set_new_allowed(True)
    cfg.model_name = args.model_name
    cfg.data_name = args.data_name
    cfg.train_config.batch_size = int(args.batch_size)
    cfg.train_config.eval_batch_size = int(args.batch_size)
    cfg.train_config.learning_rate = args.lr
    cfg.train_config.optimizer = args.optimizer

    if args.model_name == 'dkt':
        cfg.dkt_config.dropout = args.dropout
    elif args.model_name == 'sakt':
        cfg.sakt_config.dropout = args.dropout
    elif args.model_name == 'dkvmn':
        cfg.dkvmn_config.dropout = args.dropout
    elif args.model_name == 'simplekt':
        cfg.simplekt_config.dropout = args.dropout
    elif args.model_name == 'diskt':
        cfg.diskt_config.dropout = args.dropout
    elif args.model_name == 'sparsekt':
        cfg.sparsekt_config.dropout = args.dropout


    cfg.freeze()

    print(cfg.train_config)
    main(cfg, 0)
