# I.	The functional structure of the input features and machine learning models for spam email data classification

## 1.1	The functional structure of the input features

The data consists of 4061 number of instances with 1812 spam emails ~39.4%.
Attribute Information: the lass column of data is label to consider the email spam (1) or not (0). Data [55-57] in array measure the length of sequences of consecutive capital letters. 
-	48 continuous real [0,100] attributes of type word_freq_WORD which is percentage of words in the e-mail that match WORD list.
-	6 continuous real [0,100] attributes of type char_freq_CHAR which is percentage of characters in the email that match CHAR
-	1 continuous real [1,...] attribute of type capital_run_length_average = average length of uninterrupted sequences of capital letters
-	1 continuous integer [1,...] attribute of type capital_run_length_longest = length of longest uninterrupted sequence of capital letters
-	1 continuous integer [1,...] attribute of type capital_run_length_total = sum of length of uninterrupted sequences of capital letters = total number of capital letters in the e-mail
-	1 nominal {0,1} class attribute of type spam = denotes whether the e-mail was considered spam (1) or not (0), i.e. unsolicited commercial e-mail.
Classification distribution:
-	Spam		1813 (39.4%)
-	Non-spam	2788 (60.6%)

## 1.2	Machine learning models for spam email data classification
Machine learning models are applied including:
-	Logistic regression
-	Neural network
-	Support Vector Machine
-	Random forest
-	Convolutional deep neural network

All machine learning models are supervised learning. The inputs are features listed above. The output is spam or non-spam.
The machine learning models are realized by using Jupyter Notebook based on Python3. The canonical models consist of Logistic regression, Neural network, Support Vector Machine and committee model Random forest use Sklearn package. In addition, CNN uses Tensorflow which extends Sklearn package for training.

# II.	Learning models and tuning

## II.1 Logistic Regression: 

The turning hyperparameter is C – regulation term, tune C to get the highest accuracy. Small C will be the reason for high variance and large C will the reason for high bias. Therefore, an appropriate value of C will give the better accuracy in logistic regression. The summary of turning C is as below:

![Accuracy of logistic regression as regularization term C](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/Accuracy_of_logistic.png)

As the result, the appropriate value of C is 1e-1 with the accuracy of logistic regression 91.7%.

## II.2 Neural network: 

The hyperparameters are number of layers, number of nodes on each layer and regulation term (alpha). The activation function is sigmoid which is appropriate for non-linear classification. The summary of the accuracy as below:

![](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/Neural_network_Accuracy.png)

Note that the structure of the neural network are [n1, n2, …, nL] whereby n¬i is the number of node in layer ith and L is the number of layers. In addition, \lambda\ is the regularization term optimizing for each network. 
As the experiment, the appropriate machine learning neural network model is:
	Three layers with the number of node in each layer is 20 ([20, 20, 20])
	Regularization term is \lambda=0.0001 corresponding to the network above
The accuracy is 90.5%.

## II.3 Support Vector Machine:

The hyperparameter is the penalty parameter C of the error term, and the kernel is linear. Similar to tuning C in logistic regression to achieve the highest accuracy, however, lower C will cause high bias and higher C will cause of high variance.

![](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/SVM_Accuracy.png)

![Accuracy of support vector machine as C](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/Accuracy_of_SVM.png)

## II.4 Random forest: 

The hyperparameter is the depth of decision tree in random forest. Choosing an appropriate depth will get an appropriate error while low computation. Too depth tree of random forest does not improve the accuracy much but the computation is expensive. The appropriate depth is at the elbow of the learning curve of accuracy corresponding to the depth.

![](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/RandomForest_Accuracy.png)

![Accuracy of Random forest as depth of decision tree](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/Accuracy_of_Random_Forest.png)

As the result, the appropriate depth in random forest is 15 which give the highest accuracy and the reasonable depth. The achieving accuracy is 93.2%

## II.5 Convolutional deep neural network: 

The convolution layers include 4 layers. The parameters are set as:

![](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/CNN_Structure.PNG)

The classification layer is set as:
-	Using sigmoid function
-	Dropout 20% (0.2)
-	Loss function is ‘sigmoid_cross_entropy_with_logits’
The result of CNN model above is:
-	Accuracy: 69.7%	
CNN seems to be not fit to the classification.

# III. Performance of models

Learning machine models with the most appropriate parameters above we obtain the performance as below

![](https://github.com/ThuongPhuongTran/Email-Classication/blob/master/Image/Model_performance.PNG)

# IV. Conclusions

The machine model giving the best result is Random forest in both accuracy and f1 score:
	Accuracy = 93.2%
	F1-score = 0.931
The results of machine learning models are quite match with the paper [1] which uses the Classification Rate (CR) to evaluate the performance.  In the paper [1] also used 10-fold cross validation for evaluation. The highest Classification Rate of [1] using Maximum likelihood (ML) is 88.7%. Therefore, as the perspective of classification on the UCI spam database, the machine models: logistic regression, neural networks and random forest have the better result. Support Vector Machine has the result mostly the same with [1]. However, CNN has a terrible result.
In CNN, filters in convolutional layers try to create abstract features by combining the neighbor features. However, the neighbor features in the data set seem to not have the similar characteristics. Therefore, the new features creating by convolution are not reasonable for classification layer. CNN is not appropriate to this database is the conclusion.
Among three Canonical Models: logistic regression, neural network, and SVM. The logistic regression has the best result. However, the accuracy and f1-score are not much different. The reason is that the logistic regression may be fit to this special data set. Meanwhile, the neural network is likely to work well for most of the data set so it has the better results for SVM. 
Especially, committee neural network – random forest has an impressive result in accuracy as well as f-score with the lower computation compared to the machine models above. The outperformance of random forest in email classification or classifying text with SVM, DT was also pointed out on [3].

# V.	References and Source code

References

[1] Yongmei Wang and Ian H. Witten, “ Modeling for Optimal Probability Prediction,”  ICML. 2002.

[2] Blake, C., Keogh, E. & Merz, C. J.,  “UCI Repository of machine learning databases [http://www.ics.uci.edu/∼mlearn/MLRepository.html],” Department of Information and Computer Science, University of California, Irvine,  1998.

[3] I. Koprinska, J. Poon, J. Clark, J. Chan,” Learning to classify e-mail,” Information Sciences, 177 (10) (2007), pp. 2167-2187.

[4] Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.

