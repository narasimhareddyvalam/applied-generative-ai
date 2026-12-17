# i have the flower sizes and i want the computer to tell me which iris it is.
# it has to pick one name out of three, so this is a classification problem.


# get the flower data, the splitter, and the 4 models from sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB




# put all the work inside one class so it stays in one place
class IrisLab:


   # the constructor. it runs the moment we make the object, so everything is ready for the methods
   def __init__(self):


       # the iris data is already inside sklearn, so we do not download anything
       self.iris = load_iris()


       # X is the 4 sizes: sepal length, sepal width, petal length, petal width
       self.X = self.iris.data


       # y is the right answer, written as 0, 1 or 2 instead of the name
       self.y = self.iris.target


       # 75 percent to train and 25 percent to test.
       # the model never sees the test part, so the score is honest.
      
       self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, train_size=0.75, test_size=0.25, random_state=0)


       # a list of 4 tuples. every tuple is a pair: the short name and the model.
       # tuple because the pair never changes, list because we want to go through them one by one
       self.models = [
           # knn looks at the 3 train flowers with the closest sizes and copies the name most of them have
           ("KNN", KNeighborsClassifier(n_neighbors=3)),


           # svm draws a border between the groups and keeps as much empty space on both sides as it can
           ("SVM", SVC()),


           # linear regression guesses numbers not names, so it gives 0.8 or 1.7 instead of a clean 0, 1 or 2.
           # that means its score is "how close the guess was", not "how many right", so it looks lower. that is normal.
           ("LR", LinearRegression()),


           # naive bayes asks which name has the biggest chance of showing these 4 sizes, and picks that one
           ("GNB", GaussianNB()),
       ]


   # self is how a method reaches the stuff we made in the constructor
   def show_data_info(self):
       print("how many flowers:", len(self.X))


       # target_names is the 3 words and feature_names is the 4 size names
       print("the 3 names:", self.iris.target_names)
       print("the 4 sizes:", self.iris.feature_names)
       print()
       print("flowers to train:", len(self.X_train))
       print("flowers to test:", len(self.X_test))
       print()


   def train_all(self):


       # the for loop opens every tuple into 2 pieces, the name and the model
       for name, model in self.models:


           # fit means learn from the train part
           model.fit(self.X_train, self.y_train)


           # score means take the test and tell us how it went
           score = model.score(self.X_test, self.y_test)


           print(f"{name} - Test set score: {score:.2f}")




# the () calls the constructor, so the data loads right here
lab = IrisLab()


# now call the methods one by one
lab.show_data_info()
lab.train_all()
