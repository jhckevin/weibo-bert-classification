import torch
from torch import nn
from torch.utils.data import DataLoader
from dataload import NUM_LABELS, NewsDataset, collate_batch, max_length
from model import NewsClassifier
from transformers import get_linear_schedule_with_warmup
from pathlib import Path

import swanlab


def evaluate(model, loader, loss_fn, device):
    """在验证集上考试：计算平均误差和准确率"""
    model.eval()  # 切换到评估模式（自动关闭 dropout）
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # 考试时不算梯度，省显存、跑得快
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask, token_type_ids)
            loss = loss_fn(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    epochs = 12
    learning_rate = 2e-5  # 微调 BERT 常用的小学习率

    save_dir = Path("./checkpoint/train")

    swanlab.init(project="news-title-classification", config={"model": "bert-base-chinese + 768-256-GELU-15",
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "dropout": 0.1,
        "max_length": max_length,
        "num_labels": NUM_LABELS,
        "device": str(device),
    })



    train_dataset = NewsDataset("train")
    eva_dataset = NewsDataset("eva")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch
    )
    eva_loader = DataLoader(
        eva_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )

    # ===== 3. 准备模型、损失函数、优化器 =====
    model = NewsClassifier(num_labels=NUM_LABELS).to(device) # 搬运到GPU
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),  # 前 10% 步数热身
        num_training_steps=total_steps
    )

    best_acc = 0.0
    global_step = 0 # 跨轮次的总步数，用于给swanlab做横坐标

    for epoch in range(1, epochs + 1):
        model.train()  # 切换到训练模式（开启 dropout）
        total_loss = 0.0
        train_correct = 0
        train_total = 0

        for step, batch in enumerate(train_loader, start=1):
            global_step += 1

            # 把这一批数据搬到和模型一样的默认设备上
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()                                      # 1. 清空上一批留下的梯度
            logits = model(input_ids, attention_mask, token_type_ids)  # 2. 前向预测分数
            loss = loss_fn(logits, labels)                             # 3. 算和正确答案的差距
            loss.backward()                                            # 4. 反向传播算梯度
            optimizer.step()
            scheduler.step()

            # 统计本批次的准确率和累计值
            preds = logits.argmax(dim=1)
            batch_correct = (preds == labels).sum().item()
            batch_acc = batch_correct / labels.size(0)

            total_loss += loss.item()
            train_correct += batch_correct
            train_total += labels.size(0)

            if global_step % 10 == 0:
                swanlab.log(
                    {
                        "train/step_loss": loss.item(),
                        "train/step_acc": train_correct / train_total,
                        "train/lr": scheduler.get_last_lr()[0],
                    },
                    step = global_step # 横轴固定10，20，10的倍数，和global_step看齐
                )

            # 每跑 30 批打印一次进度
            if step % 30 == 0:
                print(f"Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # 跑完一轮训练集，去验证集
        train_epoch_loss = total_loss / len(train_loader)
        train_epoch_acc = train_correct / train_total
        eva_loss, eva_acc = evaluate(model, eva_loader, loss_fn, device)

        print(
            f"=== Epoch {epoch} 结束 === | "
            f"本轮训练Loss: {train_epoch_loss:.4f} | "
            f"本轮训练acc: {train_epoch_acc:.4f} | "
            f"本轮本次验证Loss: {eva_loss:.4f} | "
            f"验证准确率: {eva_acc:.4f} ==="
        )

        # checkpoint-best：只要这次考得比之前高，就把模型参数存下来
        if eva_acc > best_acc:
            best_acc = eva_acc
            if not save_dir.exists():
                save_dir.mkdir(parents=True)
            torch.save(model.state_dict(), save_dir / "best.pt")
            print(f"已保存新最佳模型，准确率: {best_acc:.4f}")

        swanlab.log(
            {
                "epoch/train_loss": train_epoch_loss,
                "epoch/train_acc": train_epoch_acc,
                "epoch/eva_loss": eva_loss,
                "epoch/eva_acc": eva_acc,
                "epoch/best_acc": best_acc,
            },
            step = epoch,
        )

    swanlab.finish()

if __name__ == "__main__":
    main()