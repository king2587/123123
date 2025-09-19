from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from datetime import datetime, timedelta
import os
import pickle
import warnings

warnings.filterwarnings('ignore')


class 零售推荐系统:
    def __init__(self, 文件路径, 缓存目录='retail_cache'):
        """
        零售数据推荐系统（完整优化版）
        :param 文件路径: 数据集文件路径
        :param 缓存目录: 缓存目录路径
        """
        # 处理文件路径
        self.文件路径 = Path(文件路径)
        if not self.文件路径.exists():
            raise FileNotFoundError(f"文件 {self.文件路径} 不存在，请检查路径")

        # 创建缓存目录
        self.缓存目录 = Path(缓存目录)
        os.makedirs(self.缓存目录, exist_ok=True)

        # 加载和预处理数据
        self.数据 = self._加载数据()
        self._预处理数据()

        # 初始化数据结构
        self.商品列表 = None
        self.客户列表 = None
        self.商品到索引 = {}
        self.客户到索引 = {}

        # 创建矩阵
        self._创建矩阵()

    def _加载数据(self):
        """安全加载Excel数据"""
        try:
            # 加载数据但不解析日期
            数据框 = pd.read_excel(
                self.文件路径,
                dtype={
                    'InvoiceNo': str,
                    'StockCode': str,
                    'Description': str,
                    'CustomerID': str,
                    'Quantity': int,
                    'UnitPrice': float
                },
                engine='openpyxl'
            )

            # 尝试转换日期
            try:
                # 检测日期类型 - 优先处理Excel序列日期
                if 数据框['InvoiceDate'].dtype == np.int64 or 数据框['InvoiceDate'].dtype == np.float64:
                    # Excel序列日期格式
                    数据框['InvoiceDate'] = pd.to_datetime(数据框['InvoiceDate'], unit='D', origin='1899-12-30')
                else:
                    # 其他日期格式
                    数据框['InvoiceDate'] = pd.to_datetime(数据框['InvoiceDate'])
            except:
                # 如果日期转换失败，使用原始日期（不推荐）
                print("警告: 日期转换失败，使用原始日期")

            return 数据框
        except ImportError:
            raise ImportError("请先安装openpyxl: pip install openpyxl")
        except Exception as 异常:
            raise Exception(f"读取Excel文件失败: {str(异常)}")

    def _预处理数据(self):
        """数据预处理"""
        # 过滤退货交易
        self.数据 = self.数据[~self.数据['InvoiceNo'].str.startswith('C', na=False)]

        # 处理缺失值
        self.数据['Description'] = self.数据['Description'].fillna('未知商品')
        self.数据['CustomerID'] = self.数据['CustomerID'].fillna('匿名_' + self.数据['InvoiceNo'])

        # 计算交易金额
        self.数据['总金额'] = self.数据['Quantity'] * self.数据['UnitPrice']

        # 过滤无效数据
        self.数据 = self.数据[
            (self.数据['Quantity'] > 0) &
            (self.数据['UnitPrice'] > 0) &
            (~self.数据['InvoiceDate'].isna())
            ]

        # 清理描述文字
        self.数据['Description'] = self.数据['Description'].str.strip().str.upper()

    def _创建矩阵(self):
        """创建交互矩阵（确保维度一致）"""
        # 确定唯一客户和商品集合
        self.客户列表 = self.数据['CustomerID'].unique()
        self.商品列表 = self.数据['StockCode'].unique()

        # 创建映射字典
        self.客户到索引 = {客户: 索引 for 索引, 客户 in enumerate(self.客户列表)}
        self.商品到索引 = {商品: 索引 for 索引, 商品 in enumerate(self.商品列表)}

        # 构建用户-商品矩阵（购买频次）
        行索引 = self.数据['CustomerID'].map(self.客户到索引)
        列索引 = self.数据['StockCode'].map(self.商品到索引)
        值 = self.数据['Quantity']

        self.用户商品矩阵 = csr_matrix(
            (值, (行索引, 列索引)),
            shape=(len(self.客户列表), len(self.商品列表))
        )

        # 构建用户-商品矩阵（交易金额）
        金额值 = self.数据['总金额']
        self.用户商品金额矩阵 = csr_matrix(
            (金额值, (行索引, 列索引)),
            shape=(len(self.客户列表), len(self.商品列表))
        )

        # 计算商品相似度矩阵（基于购买频次）
        self.商品相似度 = cosine_similarity(self.用户商品矩阵.T)

        # 热门商品（用于冷启动）
        self.热门商品 = self.数据.groupby('StockCode')['总金额'].sum().sort_values(ascending=False)

    def 为用户推荐(self, 客户ID, 推荐数量=5):
        """
        为用户推荐商品（基于相似用户）
        :param 客户ID: 客户ID
        :param 推荐数量: 推荐商品数量
        :return: 推荐商品列表
        """
        # 冷启动处理
        if 客户ID not in self.客户到索引:
            print(f"\n客户 {客户ID} 不存在，将推荐热门商品")
            return self.获取热门商品(推荐数量)

        # 获取当前用户索引
        客户索引 = self.客户到索引[客户ID]

        # 计算当前用户与其他用户的相似度
        用户相似度 = cosine_similarity(
            self.用户商品矩阵[客户索引],
            self.用户商品矩阵
        ).flatten()

        # 排除自己并取前20个最相似用户
        用户相似度[客户索引] = -1
        相似用户 = np.argsort(-用户相似度)[1:21]

        # 聚合相似用户的购买记录
        合并购买 = self.用户商品矩阵[相似用户].mean(axis=0)

        # 转换为数组并排除当前用户已购商品
        合并分数 = np.asarray(合并购买).flatten()
        已购买 = np.asarray(self.用户商品矩阵[客户索引].todense()).flatten() > 0
        合并分数[已购买] = -1

        # 获取推荐商品
        推荐索引 = np.argsort(-合并分数)[:推荐数量]
        return self._获取商品详情([self.商品列表[i] for i in 推荐索引 if 合并分数[i] > 0])

    def 推荐相似商品(self, 商品代码, 推荐数量=5):
        """
        推荐相似商品
        :param 商品代码: 商品代码
        :param 推荐数量: 推荐商品数量
        :return: 相似商品列表
        """
        if 商品代码 not in self.商品到索引:
            print(f"\n商品 {商品代码} 不存在，请检查商品代码")
            return []

        # 获取商品索引
        商品索引 = self.商品到索引[商品代码]

        # 获取相似度最高的商品
        相似度分数 = self.商品相似度[商品索引]

        # 排除自己并取Top N
        推荐索引 = np.argsort(-相似度分数)[1:推荐数量 + 1]
        return self._获取商品详情([self.商品列表[i] for i in 推荐索引])

    def 获取热门商品(self, 推荐数量=5):
        """
        获取热门商品
        :param 推荐数量: 商品数量
        :return: 热门商品列表
        """
        # 取前n个热门商品
        热门商品代码 = self.热门商品.head(推荐数量).index.tolist()
        return self._获取商品详情(热门商品代码)

    def _获取商品详情(self, 商品代码列表):
        """
        获取商品详细信息
        :param 商品代码列表: 商品代码列表
        :return: 商品详情字典列表
        """
        详情 = []
        for 代码 in 商品代码列表:
            # 查找商品详情
            商品数据 = self.数据[self.数据['StockCode'] == 代码]
            if len(商品数据) > 0:
                商品 = 商品数据.iloc[0]
                详情.append({
                    '商品代码': 代码,
                    '商品描述': 商品['Description'],
                    '单价': 商品['UnitPrice'],
                    '热度': self.热门商品.get(代码, 0)
                })
        return 详情

    def 分析客户(self, 客户ID):
        """
        分析客户行为
        :param 客户ID: 客户ID
        :return: 客户行为分析结果
        """
        if 客户ID not in self.客户到索引:
            return {"错误": "客户不存在"}

        # 提取客户交易数据
        客户数据 = self.数据[self.数据['CustomerID'] == 客户ID]

        # 计算统计数据
        首次购买 = 客户数据['InvoiceDate'].min()
        最近购买 = 客户数据['InvoiceDate'].max()
        总消费 = 客户数据['总金额'].sum()
        平均订单金额 = 客户数据.groupby('InvoiceNo')['总金额'].sum().mean()
        最爱商品 = 客户数据.groupby('StockCode')['Quantity'].sum().idxmax()

        return {
            '客户ID': 客户ID,
            '首次购买时间': 首次购买,
            '最近购买时间': 最近购买,
            '总交易次数': 客户数据['InvoiceNo'].nunique(),
            '总商品数量': 客户数据['Quantity'].sum(),
            '总消费金额': 总消费,
            '平均订单金额': 平均订单金额,
            '最爱商品': self._获取商品详情([最爱商品])[0]
        }


def 显示菜单():
    """显示交互菜单"""
    print("\n" + "=" * 50)
    print("零售推荐系统".center(40))
    print("=" * 50)
    print("1. 为客户推荐商品")
    print("2. 查找相似商品")
    print("3. 查看热门商品")
    print("4. 分析客户行为")
    print("5. 退出系统")
    print("=" * 50)


def 主程序():
    try:
        # 使用原始字符串处理路径
        文件路径 = r'C:\Users\占磊\Downloads\Online Retail.xlsx'

        print("正在初始化零售推荐系统...")
        推荐器 = 零售推荐系统(文件路径)
        print("系统初始化成功!")

        # 打印矩阵维度
        print(f"\n用户-商品矩阵维度: {推荐器.用户商品矩阵.shape}")
        print(f"商品相似度矩阵维度: {推荐器.商品相似度.shape}")

        while True:
            显示菜单()
            选择 = input("请选择操作(1-5): ").strip()

            if 选择 == '1':
                # 为客户推荐商品
                客户ID = input("\n请输入客户ID: ").strip()
                print(f"\n正在为客户 {客户ID} 生成推荐...")
                推荐结果 = 推荐器.为用户推荐(客户ID)

                if 推荐结果:
                    print(f"\n为客户 {客户ID} 推荐的商品:")
                    for 商品 in 推荐结果:
                        print(f"- {商品['商品代码']}: {商品['商品描述']} (¥{商品['单价']:.2f})")
                else:
                    print("无推荐结果")

            elif 选择 == '2':
                # 查找相似商品
                商品代码 = input("\n请输入商品代码: ").strip()
                print(f"\n正在查找与 {商品代码} 相似的商品...")
                相似商品 = 推荐器.推荐相似商品(商品代码)

                if 相似商品:
                    print(f"\n与商品 {商品代码} 相似的商品:")
                    for 商品 in 相似商品:
                        print(f"- {商品['商品代码']}: {商品['商品描述']} (¥{商品['单价']:.2f})")
                else:
                    print("无相似商品")

            elif 选择 == '3':
                # 查看热门商品
                print("\n正在获取热门商品...")
                热门商品 = 推荐器.获取热门商品()

                if 热门商品:
                    print("\n当前最热门的商品:")
                    for 商品 in 热门商品:
                        print(f"- {商品['商品代码']}: {商品['商品描述']} (¥{商品['单价']:.2f})")
                else:
                    print("无热门商品数据")

            elif 选择 == '4':
                # 分析客户行为
                客户ID = input("\n请输入要分析的客户ID: ").strip()
                print(f"\n正在分析客户 {客户ID} 的行为...")
                分析结果 = 推荐器.分析客户(客户ID)

                if '错误' not in 分析结果:
                    print("\n客户分析结果:")
                    print(f"客户ID: {分析结果['客户ID']}")
                    print(f"首次购买时间: {分析结果['首次购买时间']}")
                    print(f"最近购买时间: {分析结果['最近购买时间']}")
                    print(f"总交易次数: {分析结果['总交易次数']}")
                    print(f"总购买商品数量: {分析结果['总商品数量']}")
                    print(f"总消费金额: ¥{分析结果['总消费金额']:.2f}")
                    print(f"平均订单金额: ¥{分析结果['平均订单金额']:.2f}")

                    最爱商品 = 分析结果.get('最爱商品', {})
                    if 最爱商品:
                        print(f"最爱商品: {最爱商品['商品代码']} - {最爱商品['商品描述']} (¥{最爱商品['单价']:.2f})")
                else:
                    print(f"\n错误: {分析结果['错误']}")

            elif 选择 == '5':
                print("\n感谢使用零售推荐系统，再见！")
                break

            else:
                print("\n无效选择，请重新输入(1-5)")

            input("\n按Enter键继续...")

    except Exception as 异常:
        print(f"\n错误: {str(异常)}")
        print("可能的解决方案:")
        print("1. 检查文件路径是否正确")
        print("2. 确保已安装openpyxl: pip install openpyxl")
        print("3. 检查Excel文件格式是否正确")
        print("4. 确认数据文件包含所需列名")


if __name__ == "__main__":
    主程序()