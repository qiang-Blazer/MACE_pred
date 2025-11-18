import torch
import torch.nn as nn
import torch.nn.functional as F

class CategoricalEmbedder(nn.Module):
    def __init__(self, num_categories, embed_dim):
        super().__init__()
        self.feature_num = len(num_categories)
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=num, embedding_dim=embed_dim) for num in num_categories
        ])
    
    def forward(self, x):
        embedded = []
        for i in range(self.feature_num):
            # 提取第i个分类变量并嵌入 [B,] -> [B, embed_dim_i]
            embedded.append(self.embeddings[i](x[:, i]))

        return torch.stack(embedded, dim=1)  # [B, feature_num, embed_dim]
    

class TimeBranch(nn.Module):
    def __init__(self,C):
        super(TimeBranch, self).__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(16)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(16, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(64, C)

    def forward(self, x):
        # [B, T, D, H, W]
        B,T,D,H,W = x.shape
        x = x.reshape(B*T,1,D,H,W)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.reshape(B,T,-1) # [B, T, C]


class SpatialBranch(nn.Module):
    def __init__(self, C, T, patch_size):
        super(SpatialBranch, self).__init__()
        self.conv1 = nn.Conv3d(T, T*2, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(T*2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(T*2, T*4, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(T*4)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(T*4, C)
        self.patch_size = patch_size

    def forward(self, x):
        # [B, T, D, H, W]
        B,T,D,H,W = x.shape
        d = D // self.patch_size
        h = H // self.patch_size
        w = W // self.patch_size
        x = x.reshape(B,T,d,self.patch_size,h,self.patch_size,w,self.patch_size)
        x = x.permute(0,2,4,6,1,3,5,7) #[B,d,h,w,T,p,p,p]
        x = x.reshape(B*d*h*w,T,self.patch_size,self.patch_size,self.patch_size)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x) #[B*d*h*w,C]
        return x.reshape(B,d*h*w,-1) # [B,d*h*w,C]


class HeartTTableNet(nn.Module):
    def __init__(self, C=512, T=30, D=128, H=128, W=128, patch_size=16):
        super().__init__()
        num_categories = [2]*16 + [3]  # 每个分类变量的类别数量
        self.categorical_embedding = CategoricalEmbedder(num_categories, C)
        self.continuous_embedding = nn.Linear(1, C)
        self.table_cls_token = nn.Parameter(torch.randn(1, 1, C))
        self.table_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=C, nhead=4, dim_feedforward=C*2, batch_first=True), num_layers=4
        )

        self.num_patches = (D // patch_size) * (H // patch_size) * (W // patch_size)
        self.spatial_cls_token = nn.Parameter(torch.randn(1, 1, C))
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, C))
        self.spatial_encoder = SpatialBranch(C, T = 30, patch_size = patch_size)
        self.spatial_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=C, nhead=4, dim_feedforward=C*2, batch_first=True), num_layers=4
        )

        self.time_cls_token = nn.Parameter(torch.randn(1, 1, C))
        self.time_pos_embed = nn.Parameter(torch.randn(1, T + 1, C))
        self.time_encoder = TimeBranch(C)
        self.time_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=C, nhead=4, dim_feedforward=C*2, batch_first=True), num_layers=4
        )

        self.cross_attention_time_2_spatial = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)
        self.cross_attention_time_2_table = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)
        self.cross_attention_spatial_2_time = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)
        self.cross_attention_spatial_2_table = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)
        self.cross_attention_table_2_spatial = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)
        self.cross_attention_table_2_time = nn.MultiheadAttention(embed_dim=C, num_heads=4, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(3*C, C),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(C, 1)
        )


    def forward(self, x, table_con, table_cat): # table_con: [B,22], table_cat: [B,17]
        
        B,T,D,H,W = x.shape
        
        spatial_features = self.spatial_encoder(x) #[B,d*w*h,C]
        spatial_cls = self.spatial_cls_token.repeat(B, 1, 1)  # [B, 1, C]
        spatial_features = torch.cat([spatial_cls, spatial_features], dim=1)  # [B, d*h*w+1, C]
        spatial_features = spatial_features + self.spatial_pos_embed  # [B, d*h*w+1, C]
        spatial_features = self.spatial_transformer(spatial_features) #[B,d*w*h+1,C]
        
        time_features = self.time_encoder(x) #[B,T,C]
        time_cls = self.time_cls_token.repeat(B, 1, 1)  # [B, 1, C]
        time_features = torch.cat([time_cls, time_features], dim=1)  # [B, T+1, C]
        time_features = time_features + self.time_pos_embed  # [B, T+1, C]
        time_features = self.time_transformer(time_features.permute(1,0,2)).permute(1,0,2) #[B,T+1,C]
        
        table_cat = self.categorical_embedding(table_cat) #[B,17,C]
        table_con = self.continuous_embedding(table_con.unsqueeze(-1)) #[B,22,C]
        table_cls = self.table_cls_token.repeat(B, 1, 1)  # [B, 1, C]
        table = torch.cat((table_cls, table_cat, table_con), dim=1) #[B,39+1,C]
        table_features = self.table_transformer(table) #[B,39+1,C]

        # 跨模态注意力
        time_cls = time_features[:, 0, :]  # [B, C]
        spatial_cls = spatial_features[:, 0, :]  # [B, C]
        table_cls = table_features[:, 0, :]  # [B, C]

        time2spatial_attn, _ = self.cross_attention_time_2_spatial(time_cls.unsqueeze(1), spatial_features[:,1:,:], spatial_features[:,1:,:])
        time2table_attn, _ = self.cross_attention_time_2_table(time_cls.unsqueeze(1), table_features[:,1:,:], table_features[:,1:,:])
        spatial2time_attn, _ = self.cross_attention_spatial_2_time(spatial_cls.unsqueeze(1), time_features[:,1:,:], time_features[:,1:,:])
        spatial2table_attn, _ = self.cross_attention_spatial_2_table(spatial_cls.unsqueeze(1), table_features[:,1:,:], table_features[:,1:,:])
        table2spatial_attn, _ = self.cross_attention_table_2_spatial(table_cls.unsqueeze(1), spatial_features[:,1:,:], spatial_features[:,1:,:])
        table2time_attn, _ = self.cross_attention_table_2_time(table_cls.unsqueeze(1), time_features[:,1:,:], time_features[:,1:,:])

        time_cls = time_cls + time2spatial_attn.squeeze(1) + time2table_attn.squeeze(1)
        spatial_cls = spatial_cls + spatial2time_attn.squeeze(1) + spatial2table_attn.squeeze(1)
        table_cls = table_cls + table2spatial_attn.squeeze(1) + table2time_attn.squeeze(1)

        x = torch.cat((time_cls, spatial_cls, table_cls), dim=1)  # [B, 3C]
        x = self.fc(x)  # [B, 1]

        return x


if __name__ == '__main__':
    video_tensor = torch.rand(2, 30, 128, 128, 128).to('cuda')
    table_continuous = torch.randn(2, 22).to('cuda')
    table_categorical = torch.randint(0, 2, (2, 17)).to('cuda')
    model = HeartTTableNet(C=256).to('cuda')
    pred = model(video_tensor, table_continuous, table_categorical)
    print(pred.shape)

