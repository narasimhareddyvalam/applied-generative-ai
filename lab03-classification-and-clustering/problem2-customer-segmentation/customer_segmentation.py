
# lab 3 problem 2
# spacej gave me income and spending for 300 customers but nobody told me the groups.
# there is no right answer to learn from, so this is unsupervised learning.
# k-means has to find the groups by itself just by looking at who sits close to who.

# pandas to read the csv, matplotlib to draw, and k-means plus the scaler from sklearn
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# put all the lab work inside one class so it stays in one place
class CustomerGroups:

    # the constructor. it runs the moment we make the object, so the data is ready for the methods
    def __init__(self, file_name):

        # read data.csv into a table
        self.data = pd.read_csv(file_name)

        # a list of the 2 columns we need, income and spending.
        # the customer id is just a name like CUST_204, it means nothing to k-means
        self.columns = ["Annual_Income_USD", "Spending_Score"]
        self.X = self.data[self.columns]

        # income is around 20000 to 140000 but spending is only 1 to 100.
        # k-means measures distance, so the big income numbers would win every time
        # and the groups would come out as income stripes only.
        # the scaler makes both columns the same size so they count the same.
        scaler = StandardScaler()
        self.X_scaled = scaler.fit_transform(self.X)

        # a tuple with the width and the height of the picture. tuple because this pair never changes
        self.figure_size = (8, 6)

        # empty for now. make_groups fills this in
        self.counts = {}

    # self is how a method reaches the stuff we made in the constructor
    def show_data_info(self):
        print("how many customers:", len(self.data))
        print("columns:", list(self.data.columns))
        print()
        print("first 5 rows:")
        print(self.data.head())
        print()

    # this method finds the 4 groups and counts how many customers are in each one
    def make_groups(self):

        # k-means drops 4 starting dots on the data, so random_state picks where they land.
        # it finds the same 4 groups every time, it just finds them in a different order
        # and the group numbers come out swapped. 15 makes our numbers match the lab picture.
        kmeans = KMeans(n_clusters=4, random_state=15)

        # fit on the scaled numbers, and predict gives back 0, 1, 2 or 3 for every customer
        groups = kmeans.fit_predict(self.X_scaled)

        # glue the group number onto the table as a new column, next to each customer
        self.data["Group"] = groups

        # dictionary. the group name is the key and how many customers it has is the value
        for i in range(4):
            name = f"Customer Group {i + 1}"
            self.counts[name] = list(groups).count(i)

        print("how many customers landed in each group:")

        # .items() gives the key and the value together
        for name, count in self.counts.items():
            print(name + ":", count)
        print()

    def draw_picture(self):

        # figsize wants a width and a height together, so we hand it the tuple
        plt.figure(figsize=self.figure_size)

        # draw one group at a time so each one gets its own colour and its own legend line
        for i in range(4):

            # take out only the rows where the Group column is i
            one_group = self.data[self.data["Group"] == i]

            # x is the income, y is the spending. alpha makes the dots see through where they pile up
            plt.scatter(one_group["Annual_Income_USD"], one_group["Spending_Score"], label=f"Customer Group {i + 1}", alpha=0.8)

        # we scaled the numbers for k-means, but we draw the real money so the picture makes sense
        plt.title("Scaled Customer Segmentation (Discovered 4 Groups)")
        plt.xlabel("Annual Income (USD)")
        plt.ylabel("Spending Score (1-100)")
        plt.legend()
        plt.grid(True)

        # keep a copy of the picture as a file, in case we need to hand it in
        plt.savefig("output.png")

        # save first then show, because show empties the picture after the window closes
        plt.show()


# the () calls the constructor, so the csv loads right here
lab = CustomerGroups("data.csv")

# now call the methods one by one
lab.show_data_info()
lab.make_groups()
lab.draw_picture()
