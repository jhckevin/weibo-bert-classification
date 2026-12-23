import csv
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import swanlab

# 脚本移入 experiment 后，从上一级 work 目录导入已有的数据、模型和评估代码。
WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK))

from linear_model import LinearClassifier
from work.dataload import NUM_LABELS, NewsDataset, collate_batch, max_length
from work.model import NewsClassifier
from work.train import evaluate


def run_experiment(dropout, save_dir, head="ffn", learning_rate=2e-5, batch_size=32,
                   weight_path=None, name=None, seed=42, group=None, log_interval=10):
    """完成一组训练，按验证准确率保存最佳权重，再用它测试一次。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 12

    # 每组单独创建目录和 SwanLab 实验，避免曲线混在一起。
    save_dir.mkdir(parents=True)
    # 旧的 Dropout 实验仍用原来的目录。新对照实验给每份权重单独命名。
    if weight_path is None:
        weight_path = save_dir / "best.pt"
    if name is None:
        name = f"dropout-{dropout}"

    print(
        f"\n===== {name} | head={head} | dropout={dropout} | "
        f"lr={learning_rate} | bs={batch_size} | seed={seed} | {device} ====="
    )
    run = swanlab.init(
        project="news-title-classification",
        name=name,
        group=group,
        config={
            "model": "bert-base-chinese",
            "head": head,
            "dropout": dropout,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_length": max_length,
            "num_labels": NUM_LABELS,
            "seed": seed,
            "log_interval": log_interval,
            "device": str(device),
        }
    )

    (save_dir / "swanlab.txt").write_text(run.url, encoding="utf-8")

    # 在每次建模前重置种子。同结构可复现初始化，不同结构的权重形状不同。
    # 给训练集单独的随机数生成器，使每一轮打乱样本的顺序也能对齐。
    torch.manual_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataset = NewsDataset("train")
    eva_dataset = NewsDataset("eva")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_batch
    )
    eva_loader = DataLoader(
        eva_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )

    # 两个分类头都在 Pooler 后面做 Dropout，不改变 BERT 内部的设置。
    if head == "linear":
        model = LinearClassifier(num_labels=NUM_LABELS, dropout=dropout)
    else:
        model = NewsClassifier(num_labels=NUM_LABELS, dropout=dropout)
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 保留 train.py 的学习率计划。前 10% 步数预热，之后线性下降。
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    best_acc = 0.0
    best_epoch = 0
    global_step = 0

    # CSV 记录每一次参数更新。SwanLab 默认每 10 步记录，多种子实验每步都记录。
    with (save_dir / "steps.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "global_step", "loss", "batch_acc", "running_acc", "lr"])

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            train_correct = 0
            train_total = 0

            for step, batch in enumerate(train_loader, start=1):
                global_step += 1
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch["token_type_ids"].to(device)
                labels = batch["labels"].to(device)

                # 用本步的学习率更新参数，再让调度器准备好下一步的学习率。
                lr = optimizer.param_groups[0]["lr"]
                optimizer.zero_grad()
                logits = model(input_ids, attention_mask, token_type_ids)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()

                # batch_acc 只统计当前批次，running_acc 统计本轮到目前为止的样本。
                preds = logits.argmax(dim=1)
                correct = (preds == labels).sum().item()
                batch_acc = correct / labels.size(0)
                train_correct += correct
                train_total += labels.size(0)
                running_acc = train_correct / train_total
                total_loss += loss.item()
                writer.writerow([epoch, global_step, loss.item(), batch_acc, running_acc, lr])

                if global_step % log_interval == 0:
                    swanlab.log({
                        "train/step_loss": loss.item(),
                        "train/step_acc": running_acc,
                        "train/batch_acc": batch_acc,
                        "train/lr": lr,
                    }, step=global_step)

                if step % 30 == 0:
                    print(f"Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

            # 每轮结束时复用 train.py 的评估函数，计算方式和之前一致。
            file.flush()
            train_loss = total_loss / len(train_loader)
            train_acc = train_correct / train_total
            eva_loss, eva_acc = evaluate(model, eva_loader, loss_fn, device)
            print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {eva_loss:.4f} | Val Acc: {eva_acc:.4f}")

            # 验证准确率相同就保留较早的一轮。每组只保留一份最佳权重。
            if eva_acc > best_acc:
                best_acc = eva_acc
                best_epoch = epoch
                torch.save(model.state_dict(), weight_path)
                print(f"保存最佳权重，第 {best_epoch} 轮，验证准确率 {best_acc:.4f}")

            # 每轮保留一条完整记录，即使离线也可以核对训练曲线。
            with (save_dir / "epochs.csv").open("a", encoding="utf-8", newline="") as log:
                row = csv.writer(log)
                if epoch == 1:
                    row.writerow(["epoch", "train_loss", "train_acc", "eva_loss", "eva_acc", "best_acc"])
                row.writerow([epoch, train_loss, train_acc, eva_loss, eva_acc, best_acc])

            swanlab.log({
                "epoch/train_loss": train_loss,
                "epoch/train_acc": train_acc,
                "epoch/eva_loss": eva_loss,
                "epoch/eva_acc": eva_acc,
                "epoch/best_acc": best_acc,
            }, step=epoch)

    # 用验证集选好模型后再读取测试集。测试结果不参与挑选权重。
    # 直接把权重读到内存，再复制给当前模型，避免在显卡上多放一份。
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    test_dataset = NewsDataset("test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )
    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
    print(
        f"{name} | Best Epoch: {best_epoch} | Best Val Acc: {best_acc:.4f} | "
        f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
    )
    swanlab.log({
        "test/best_epoch": best_epoch,
        "test/loss": test_loss,
        "test/acc": test_acc,
    }, step=best_epoch)
    swanlab.finish()
    return best_epoch, best_acc, test_loss, test_acc


