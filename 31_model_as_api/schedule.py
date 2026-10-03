import dill
import pandas as pd

from apscheduler.schedulers.blocking import BlockingScheduler
import tzlocal

with open('model/loan_pipe.pkl', 'rb') as file:
    model = dill.load(file)['model']

df = pd.read_csv('model/data/loan_test.csv')

sched = BlockingScheduler(timezone=tzlocal.get_localzone_name())


@sched.scheduled_job('interval', seconds=5)
def on_time():
    data = df.sample(n=5)
    preds = model.predict(data.drop('Loan_ID', axis=1))
    result = data[['Loan_ID']].copy()
    result['preds'] = ['Y' if p == 1.0 else 'N' for p in preds]
    print(result)
    print('-' * 30)


if __name__ == '__main__':
    sched.start()
