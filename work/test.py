import token

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataload import NewsDataset, collate_batch, NUM_LABELS
from model import NewsClassifier

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    model_path = "./checkpoint/train/best.pt"

    test_dataset = NewsDataset('test')
    test_loader = DataLoader(
        test_dataset,
        batch_size= batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=4,
    )

    model = NewsClassifier(num_labels=NUM_LABELS).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    loss_fn = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            labels = batch['labels'].to(device)

            logits = model(input_ids, attention_mask, token_type_ids)
            loss = loss_fn(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total +=  labels.size(0)

    test_loss = total_loss / len(test_loader)
    test_acc = correct / total
    print(f"=== 测试完成 | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} ===")


if __name__ == "__main__":
    main()